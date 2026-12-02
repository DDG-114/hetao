"""Independently re-score archived short-term products on the original minute meter."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

TZ='America/Los_Angeles'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(original_csv, paths):
    raw=pd.read_csv(original_csv,usecols=['Date','Huang_E4102_kW'])
    raw.index=pd.DatetimeIndex(pd.to_datetime(raw.pop('Date'))).tz_localize(TZ,ambiguous='NaT').tz_convert('UTC')
    raw=raw.loc[raw.index.notna()]
    q=raw.Huang_E4102_kW.resample('15min').agg(['mean','count'])
    meter=q['mean'].where(q['count'].eq(15))
    out={'meter_sha256':digest(original_csv),'products':{}}
    for tag,path in paths.items():
        a=pd.read_csv(path,low_memory=False)
        target=pd.to_datetime(a.target_start_utc,utc=True,format='mixed')
        issue=pd.to_datetime(a.issue_utc,utc=True,format='mixed')
        ends=pd.to_datetime(a.target_end_utc,utc=True,format='mixed')
        np.testing.assert_array_equal(a.scored,a.step.gt(12) if tag=='4h' else a.step.eq(1))
        np.testing.assert_array_equal((target-issue).dt.total_seconds(),900*(a.step-1))
        np.testing.assert_array_equal((ends-target).dt.total_seconds(),np.full(len(a),900))
        actual=meter.reindex(target).to_numpy()
        np.testing.assert_allclose(a.observed,actual,rtol=0,atol=1e-7,equal_nan=True)
        m=target.dt.tz_convert(TZ).dt.strftime('%Y-%m')
        rows=[]
        for month in ('2019-09','2019-10'):
            mask=(a.scored&m.eq(month)&np.isfinite(actual)).to_numpy()
            errors=a.prediction.to_numpy()[mask]-actual[mask]
            rmse=float(np.sqrt(np.mean(np.square(errors))))
            rows.append({'month':month,'points':int(mask.sum()),'rmse_kw':rmse,
                         'capacity_30_rmse_accuracy':100-100*rmse/30,
                         'capacity_30_1_rmse_accuracy':100-100*rmse/30.1})
        out['products'][tag]={'source_sha256':digest(path),'rows':rows}
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for key in ('meter','near','four-hour','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    out=compare(a.meter,{'near':a.near,'4h':a.four_hour})
    a.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

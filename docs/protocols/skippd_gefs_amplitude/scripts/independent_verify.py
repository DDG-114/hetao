"""Verify original Stanford product, fallback rows, final meter scores and artifact hashes independently."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

TZ = 'America/Los_Angeles'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root, old_root, raw_path, gefs_path):
    freeze_path=root/'freeze.json'
    freeze=json.loads(freeze_path.read_text())
    assert digest(root/'pretest_receipt.json')==freeze['pretest_receipt_sha256']
    assert digest(raw_path)==freeze['file_sha256']['meter']
    assert digest(gefs_path)==freeze['file_sha256']['gefs']
    raw=pd.read_csv(raw_path, usecols=['Date','Huang_E4102_kW'])
    raw.index=pd.DatetimeIndex(pd.to_datetime(raw.pop('Date'))).tz_localize(TZ,ambiguous='NaT').tz_convert('UTC')
    raw=raw.loc[raw.index.notna()]
    assert not raw.index.has_duplicates
    meter=raw.Huang_E4102_kW.resample('15min').agg(['mean','count'])
    exact=meter['mean'].where(meter['count'].eq(15))
    with np.load(gefs_path) as data:
        cycle,leads,weather,received=(data[k] for k in ('cycle','leads','weather','received_utc'))
    checks={}
    predictions=[]
    for branch,delay,old in (('primary',0,old_root/'skippd_2019/d1/test_predictions.csv.gz'),
                             ('delay60',60,old_root/'delay6/skippd_2019/d1/test_predictions.csv.gz')):
        handle=root/branch
        signed=json.loads((handle/'official_receipt.json').read_text())
        names={'source_predictions_sha256':old,'output_predictions_sha256':handle/'test_predictions.csv.gz',
               'trigger_days_sha256':handle/'trigger_days.csv','first_quarter_receipt_sha256':handle/'first_quarter_receipt.csv.gz',
               'frozen_model_sha256':freeze_path}
        for key,file in names.items():
            assert digest(file)==signed[key]
        original=pd.read_csv(old,low_memory=False)
        fresh=pd.read_csv(handle/'test_predictions.csv.gz',low_memory=False)
        pd.testing.assert_frame_equal(original.drop(columns=['prediction']),fresh.drop(columns=['prediction']),check_exact=True)
        row=pd.read_csv(handle/'first_quarter_receipt.csv.gz',low_memory=False)
        days=pd.read_csv(handle/'trigger_days.csv',low_memory=False)
        issued=pd.to_datetime(fresh.issue_utc,utc=True,format='mixed')
        target=pd.to_datetime(fresh.target_start_utc,utc=True,format='mixed')
        ending=pd.to_datetime(fresh.target_end_utc,utc=True,format='mixed')
        assert len(fresh)==31392 and issued.nunique()==109
        assert (fresh.groupby(issued).size()==288).all()
        assert issued.dt.tz_convert(TZ).dt.strftime('%H:%M').eq('23:45').all()
        assert ((target-issued).dt.total_seconds()==900*fresh.step).all()
        assert ((ending-target).dt.total_seconds()==900).all()
        mask=(fresh.step<=96).to_numpy()
        np.testing.assert_array_equal(mask,fresh.scored)
        raw_observed=exact.reindex(target).to_numpy()
        np.testing.assert_allclose(fresh.observed,raw_observed,rtol=0,atol=1e-7,equal_nan=True)
        np.testing.assert_array_equal(row.issue.astype(int),pd.DatetimeIndex(issued[mask]).as_unit('s').asi8)
        np.testing.assert_array_equal(row.target.astype(int),pd.DatetimeIndex(target[mask]).as_unit('s').asi8)
        np.testing.assert_allclose(row.baseline_kw,original.loc[mask,'prediction'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(row.candidate_kw,fresh.loc[mask,'prediction'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(row.observed_kw,raw_observed[mask],rtol=0,atol=1e-7,equal_nan=True)
        assert ((row.gefs_latest_receipt_utc<0)|(row.gefs_latest_receipt_utc+delay*60<=row.issue)).all()
        match=np.searchsorted(cycle,row.issue.to_numpy(),side='right')-1
        index=np.searchsorted(leads,(row.target.to_numpy()+450-cycle[match])/3600,side='left')
        bounds=(match>=0)&(index<len(leads))&((row.target.to_numpy()+450-cycle[match])>21600)
        selected_receipts=received[match,index.clip(0,len(leads)-1)]
        model_values=weather[match,index.clip(0,len(leads)-1)]
        present=(selected_receipts>=0)&(selected_receipts+delay*60<=row.issue.to_numpy()[:,None])&bounds[:,None]
        recovered=np.where(present & np.isfinite(model_values).any(axis=(2,3)), selected_receipts,-1).max(axis=1)
        np.testing.assert_array_equal(row.gefs_latest_receipt_utc,recovered)
        expected_gate=days.daily_gefs_ratio.notna() & days.daily_gefs_ratio.le(freeze['gate'])
        np.testing.assert_array_equal(expected_gate,days.triggered)
        verify_ratios=[]
        for issue,block in row.groupby('issue',sort=True):
            roof=block.geometry_kw.to_numpy()
            match=(roof>=.6)&np.isfinite(block.gefs_ratio)
            energy_ratio=roof[match].sum()/roof[roof>=.6].sum()
            verify_ratios.append(float(np.average(block.gefs_ratio[match],weights=roof[match])) if energy_ratio>=.8 else np.nan)
        np.testing.assert_allclose(verify_ratios,days.daily_gefs_ratio,rtol=0,atol=1e-12,equal_nan=True)
        fresh_eligible=np.asarray(row.triggered & row.geometry_kw.gt(0))
        np.testing.assert_array_equal(fresh_eligible,row.corrected_daytime)
        np.testing.assert_allclose(row.loc[fresh_eligible,'candidate_kw'],
            .5*row.loc[fresh_eligible,'baseline_kw'] + .5*row.loc[fresh_eligible,'calibrated_ratio']*row.loc[fresh_eligible,'geometry_kw'],
            rtol=0,atol=1e-10)
        np.testing.assert_array_equal(row.loc[~fresh_eligible,'candidate_kw'],row.loc[~fresh_eligible,'baseline_kw'])
        np.testing.assert_array_equal(fresh.loc[~mask,'prediction'],original.loc[~mask,'prediction'])
        comparisons={}
        month=target.dt.tz_convert(TZ).dt.strftime('%Y-%m')
        for m in ('2019-09','2019-10','2019-11','2019-12'):
            use=mask & month.eq(m).to_numpy() & np.isfinite(raw_observed)
            if not use.any():
                comparisons[m]={'points':0};continue
            f=fresh.prediction.to_numpy()[use]-raw_observed[use]
            old_err=original.prediction.to_numpy()[use]-raw_observed[use]
            sse=float(np.sum(np.square(f)))
            base_sse=float(np.sum(np.square(old_err)))
            acc30=100-100*np.sqrt(sse/use.sum())/30
            acc301=100-100*np.sqrt(sse/use.sum())/30.1
            check=next(info for info in signed['monthly'] if info['month']==m)
            assert abs(check['candidate']['rmse_accuracy_pct']-acc30)<1e-10
            comparisons[m]={'points':int(use.sum()),'sse':sse,'original_sse':base_sse,'accuracy_cap30':acc30,
                            'accuracy_cap30_1':acc301,'changed_scoring_predictions':int(np.count_nonzero(f!=old_err))}
        focus=days[days.day.eq('2019-09-18')].iloc[0]
        drow=row[row.day.eq('2019-09-18')]
        predictions.append(fresh.prediction.to_numpy())
        checks[branch]={'metrics':comparisons,'gate_frequency':int(days.triggered.sum()),
                        'frozen_product_rows':int(len(fresh)),'starting_issue_utc':str(issued.min()),'last_issue_utc':str(issued.max()),
                        'known_original_meter_rows_including_nonscored_targets':int(np.isfinite(raw_observed).sum()),
                        'off_gate_and_night_unchanged':True,'later_two_days_unchanged':True,
                        'sep18':{'GEFS_ratio':float(focus.daily_gefs_ratio),'calibrated_ratio':float(focus.calibrated_ratio),
                                 'latest_used_GEFS_receipt_utc':str(pd.to_datetime(focus.latest_receipt_utc,unit='s',utc=True)),
                                 'candidate_kwh':float(.25*drow.candidate_kw.sum()),'baseline_kwh':float(.25*drow.baseline_kw.sum()),
                                 'meter_kwh':float(.25*drow.observed_kw.sum())}}
    np.testing.assert_array_equal(*predictions)
    checks['extra_60_minute_buffer_exact_match']=True
    return checks


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for key in ('output','old','raw','gefs'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    report=verify(a.output,a.old,a.raw,a.gefs)
    (a.output/'independent_receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

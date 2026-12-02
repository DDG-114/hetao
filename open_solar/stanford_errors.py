"""Locate Stanford D+1 forecast errors on paired, observed local calendar dates."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(baseline, additional, output):
    index=["zone","issue_utc","target_start_utc","step"]
    fields=[*index,"scored","observed","prediction","capacity"]
    old=pd.read_csv(baseline,usecols=fields).set_index(index).sort_index()
    new=pd.read_csv(additional,usecols=fields).set_index(index).sort_index()
    if not old.index.is_unique or not old.index.equals(new.index) or not old.scored.equals(new.scored):
        raise ValueError("Paired rooftop forecast origins, key or scoring mask changed")
    for name in ("observed","capacity"):
        np.testing.assert_allclose(old[name],new[name],equal_nan=True,rtol=0,atol=1e-8)
    if not old.capacity.eq(30.).all():
        raise ValueError("Unexpected Stanford capacity")
    mask=old.scored & old.observed.notna()
    clock=pd.to_datetime(old[mask].index.get_level_values("target_start_utc"),utc=True).tz_convert("America/Los_Angeles")
    residual=(old.prediction-old.observed)[mask].to_numpy()
    alternative=(new.prediction-new.observed)[mask].to_numpy()
    df=pd.DataFrame({"date":clock.date,"midday":(clock.hour>=9)&(clock.hour<16),"err":residual,"alt":alternative})
    rows=[]
    for date,group in df.groupby("date"):
        err,alt=group.err,group.alt
        rows.append({"当地日期":date.isoformat(),"有真值评分点":len(group),"基准平方误差_kW2":(err**2).sum(),
            "低云预报平方误差_kW2":(alt**2).sum(),"基准9至16时平方误差_kW2":(err[group.midday]**2).sum(),
            "低云预报9至16时平方误差_kW2":(alt[group.midday]**2).sum(),"基准日RMSE_kW":np.sqrt((err**2).mean()),
            "低云预报日RMSE_kW":np.sqrt((alt**2).mean()),"基准日平均偏差_kW":err.mean(),"低云预报日平均偏差_kW":alt.mean()})
    pd.DataFrame(rows).to_csv(output,index=False,encoding="utf-8-sig",float_format="%.8f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","additional","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    compare(a.baseline,a.additional,a.output)

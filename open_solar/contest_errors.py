"""Paired error contribution of observed daily PV changes on the 15 distinct contest months."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .contest_replay import read_intervals
from .panel_model import PRODUCTS


def compare(before, after, data, output):
    base = data/"gefcom2014_solar/Solar"
    observed = pd.concat((read_intervals(base/"Task 15/train15.csv",["POWER"]),
                   read_intervals(base/"Solution to Task 15/Solution to Task 15.csv",["POWER"])))
    if observed.index.has_duplicates:
        raise ValueError("Overlapping official history and final solution")
    results = []
    for product in PRODUCTS:
        pairs = []
        keys = ["zone","issue_utc","step","target_start_utc"]
        cols = [*keys,"observed","prediction","scored"]
        for t in range(1,16):
            file = Path(f"gefcom_task_{t:02d}")/product/"test_predictions.csv.gz"
            other = pd.read_csv(before/file,usecols=cols).query("scored").set_index(keys).sort_index()
            new = pd.read_csv(after/file,usecols=cols).query("scored").set_index(keys).sort_index()
            if not new.index.equals(other.index) or not np.allclose(other.observed,new.observed,equal_nan=True):
                raise ValueError("Cannot pair differences across identical scored origins")
            table = new.reset_index()
            now = pd.to_datetime(table.target_start_utc,utc=True)
            previous = now-pd.Timedelta(days=1)
            target_index = pd.MultiIndex.from_arrays([table.zone,now],names=["ZONEID","time"])
            history_index = pd.MultiIndex.from_arrays([table.zone,previous],names=["ZONEID","time"])
            meter = observed.POWER.reindex(target_index).to_numpy()
            old_power = observed.POWER.reindex(history_index).to_numpy()
            np.testing.assert_allclose(meter,table.observed,rtol=0,atol=1e-7,equal_nan=True)
            ok = np.isfinite(meter)&np.isfinite(old_power)
            pairs.append(pd.DataFrame({"zone":table.zone.to_numpy()[ok],"target":now.to_numpy()[ok],
                    "ramp":np.abs(meter[ok]-old_power[ok])>=.20,
                    "earlier_error":(other.prediction.to_numpy()[ok]-meter[ok])**2,
                    "jma_error":(table.prediction.to_numpy()[ok]-meter[ok])**2}))
        table = pd.concat(pairs,ignore_index=True)
        if table.duplicated(["zone","target"]).any():
            raise ValueError("External scoring months overlap")
        for site in (0,1,2,3):
            subset = table if site==0 else table[table.zone==site]
            for ramp,group in subset.groupby("ramp"):
                old,new = group.earlier_error,group.jma_error
                results.append({"时域":{"near":"1 小时","4h":"第 4 小时","d1":"日前 D+1"}[product],
                     "站点":str(site) if site else "全部","与上一日同时刻的实测功率变化":"至少20%容量" if ramp else "低于20%容量",
                     "时点数":len(group),"时点占比%":100*len(group)/len(subset),
                     "上一轮分组RMSE%容量":100*np.sqrt(old.mean()),"本轮分组RMSE%容量":100*np.sqrt(new.mean()),
                     "上一轮平方误差占比%":100*old.sum()/subset.earlier_error.sum(),
                     "本轮平方误差占比%":100*new.sum()/subset.jma_error.sum()})
    pd.DataFrame(results).to_csv(output,index=False,encoding="utf-8-sig",float_format="%.5f")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("before","after","data","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    compare(a.before,a.after,a.data,a.output)

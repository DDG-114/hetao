"""Describe the hindsight ceiling of a fixed pool of already issued Stanford forecasts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .run import file_hash, save_json


DEFAULT=("analogue","bounds","coastal","discussion","goes_day","hourly","mos","multiyear",
         "ndfd","point","recent","regional","roof","shortwave","taf")
KEYS=["issue_utc","target_start_utc","step"]


def read(path):
    df = pd.read_csv(path,usecols=[*KEYS,"observed","prediction","scored","capacity"])
    if not np.array_equal(df.scored,df.step.between(1,96)) or not df.capacity.eq(30).all():
        raise ValueError(f"Invalid scored mask in {path}")
    subset = df.loc[df.scored&df.observed.notna()].set_index(KEYS).sort_index()
    if subset.index.has_duplicates or not np.isfinite(subset.prediction).all():
        raise ValueError(f"Invalid scored data in {path}")
    return subset


def replay(root, methods, output):
    path = lambda name: root/"evidence"/name/"skippd_2019/d1/test_predictions.csv.gz"
    baseline = read(path("coastal"))
    ref = baseline.observed
    error = {}
    sources = {}
    for key in methods:
        file = path(key)
        frame = read(file)
        if not frame.index.equals(baseline.index):
            raise ValueError(f"Different origins or targets in {file}")
        np.testing.assert_allclose(frame.observed,ref,rtol=0,atol=1e-8)
        sources[key] = file_hash(file)
        error[key] = np.square(frame.prediction.to_numpy()-ref.to_numpy())
    dates = pd.to_datetime(baseline.index.get_level_values("target_start_utc"),utc=True,format="mixed").tz_convert("America/Los_Angeles")
    squared = pd.DataFrame(error)
    report = []
    for month in dates.strftime("%Y-%m").unique():
        subset = dates.strftime("%Y-%m")==month
        observed = squared.loc[subset]
        daily = observed.groupby(dates[subset].date).sum()
        count = int(subset.sum())
        monthly_error = daily.sum()
        score = lambda total: float(100*(1-np.sqrt(total/count)/30.))
        report.append({"月份":month,"有实测点":count,"有实测日":len(daily),
                       "原冻结方案RMSE准确率%":score(monthly_error["coastal"]),
                       "事后最佳单模型RMSE准确率%":score(monthly_error.min()),
                       "事后逐日起用最佳模型RMSE准确率%":score(daily.min(axis=1).sum()),
                       "事后逐点选最佳模型RMSE准确率%":score(observed.min(axis=1).sum())})
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(report).to_csv(output/"Stanford模型互补性诊断.csv",index=False,encoding="utf-8-sig",float_format="%.6f")
    save_json(output/"headroom_sources.json",{"forecast_sha256":sources,"comparison_points":len(ref),
              "test_observations_used_to_choose_model_for_diagnostic_only":True})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--methods",nargs="+",default=DEFAULT)
    a=p.parse_args()
    replay(a.root,a.methods,a.output)

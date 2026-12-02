"""Re-score exported files against the original meter/competition CSVs, without model code."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(root, data, dataset, task, name, *, truth_csv=None, group=None):
    group = group or ("skippd_2019" if dataset=="skippd" else f"gefcom_task_{task:02d}")
    source = root/group/name
    frame = pd.read_csv(source/"test_predictions.csv.gz", low_memory=False)
    for col in ("issue_utc","target_start_utc","target_end_utc","history_end_utc","weather_cycle_utc","regional_cycle_utc","shortwave_cycle_utc","cfs_cycle_utc"):
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed")
    if frame.duplicated(["zone","issue_utc","step"]).any() or not np.isfinite(frame.prediction).all():
        raise ValueError("Duplicate forecast or missing prediction")
    step = pd.Timedelta(minutes=15 if dataset=="skippd" else 60)
    per_hour = int(pd.Timedelta(hours=1)/step)
    horizon = {"near":1,"4h":4*per_hour,"d1":72*per_hour}[name]
    expected_score = (frame.step>3*per_hour) if name=="4h" else (frame.step<=24*per_hour if name=="d1" else frame.step==1)
    if not np.array_equal(expected_score,frame.scored):
        raise ValueError("Scored lead mismatch")
    if not frame.groupby(["zone","issue_utc"]).size().eq(horizon).all():
        raise ValueError("Incomplete forecast product")
    actual_start = frame.issue_utc + step*(frame.step-1+int(name=="d1"))
    if (actual_start!=frame.target_start_utc).any() or (frame.target_end_utc!=actual_start+step).any():
        raise ValueError("Invalid output chronology")
    if (frame.history_end_utc>frame.issue_utc).any():
        raise ValueError("History after issue")
    for col,delay in (("weather_cycle_utc",6 if dataset=="skippd" else 0),("regional_cycle_utc",4),("shortwave_cycle_utc",4),("cfs_cycle_utc",6)):
        if col in frame and (frame[col]+pd.Timedelta(hours=delay)>frame.issue_utc).any():
            raise ValueError("Weather cycle after issue")
    if dataset=="skippd":
        raw = pd.read_csv(truth_csv or data/"skippd/raw_pv/2019_pv_raw.csv",parse_dates=["Date"]).set_index("Date")
        raw.index = raw.index.tz_localize("America/Los_Angeles",ambiguous="NaT").tz_convert("UTC")
        raw = raw.loc[raw.index.notna()]
        grouped = raw["Huang_E4102_kW"].resample("15min",closed="left",label="left").agg(["mean","count"])
        observations = grouped["mean"].where(grouped["count"].eq(15)).reindex(frame.target_start_utc).to_numpy()
        cap, tz = 30., "America/Los_Angeles"
    else:
        raw = pd.read_csv(truth_csv or data/f"gefcom2014_solar/Solar/Task {task}/train{task}.csv")
        raw["end"] = pd.to_datetime(raw.TIMESTAMP,format="%Y%m%d %H:%M",utc=True)
        source_index = pd.MultiIndex.from_arrays([frame.zone,frame.target_end_utc],names=["ZONEID","end"])
        observations = raw.set_index(["ZONEID","end"]).POWER.reindex(source_index).to_numpy()
        cap, tz = 1., "UTC"
    if not np.allclose(frame.observed,observations,equal_nan=True,atol=1e-7,rtol=0):
        raise ValueError("Exported truth disagrees with raw measured power")
    if not frame.capacity.eq(cap).all():
        raise ValueError("Acceptance capacity mismatch")
    if name=="d1":
        first = frame.loc[frame.step==1,"target_start_utc"].dt.tz_convert(tz)
        if ((first.dt.hour!=0)|(first.dt.minute!=0)).any():
            raise ValueError("D+1 start is not midnight")
    y = frame.loc[expected_score].copy()
    y["month"] = y.target_start_utc.dt.tz_convert(tz).dt.strftime("%Y-%m")
    err = (y.prediction-y.observed)/cap
    y["absolute"], y["squared"] = err.abs(),err.pow(2)
    monthly = y.groupby(["zone","month"]).agg(expected=("step","size"),observed=("observed","count"),
                                               mae=("absolute","mean"),mse=("squared","mean")).reset_index()
    monthly["mae_accuracy"] = 100*(1-monthly.mae)
    monthly["rmse_accuracy"] = 100*(1-np.sqrt(monthly.mse))
    metric = ["mae_accuracy","rmse_accuracy"]
    scores = monthly.dropna(subset=metric).groupby("zone")[metric].mean().mean().to_dict()
    reported = json.loads((source/"test.json").read_text())
    for key in metric:
        if abs(scores[key]-reported[key])>1e-4:
            raise ValueError(f"Independent {key} differs from model report")
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Unscorable export")
    monthly.to_csv(source/"audit_monthly.csv",index=False)
    result = {**scores,"expected_scoring_points":len(y),"observed_scoring_points":int(y.observed.notna().sum()),
              "output_steps_per_issue":horizon,"station_issues":int(frame.groupby(["zone","issue_utc"]).ngroups),
              "raw_truth_verified":True,"availability_verified_under_configured_lags":True}
    (source/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--dataset",required=True,choices=["skippd","gefcom"])
    p.add_argument("--task",type=int,default=1)
    p.add_argument("--product",choices=["near","4h","d1"],required=True)
    args=p.parse_args()
    print(json.dumps(audit(args.run,args.data,args.dataset,args.task,args.product)))

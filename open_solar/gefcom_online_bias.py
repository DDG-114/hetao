"""Causal rolling residual correction for the sealed Canberra TAF forecasts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import audit
from .civil_day import verify as verify_civil
from .run import Scoring, file_hash, save_json

DAY = 86400
CASES = (("utc","4h"), ("utc","d1"), ("local","d1"))
WEIGHTS = (0., .25, .5, .75, 1.)
WINDOW = 28 * DAY
HALF_LIFE = 9 * DAY
RADIUS = .2
MINIMUM_CLEAR = .12
SHRINKAGE = 24
REGIME_SCORE_GAIN = .02
MAX_TRANSMISSION_CHANGE = .16
METRICS = ("mae_accuracy", "rmse_accuracy")
KEYS = ("zone", "issue_utc", "target_start_utc", "step")
BASELINE_BRANCH = {"history":"", "official":"official_rolling", "delay":"delay_sensitivity"}


def read_json(path):
    return json.loads(path.read_text())


def trace(args, clock, relative, family):
    where = args.trace/clock/relative
    entry = read_json(where/f"{family}.json")
    route = where/f"{family}.csv.gz"
    kind = "validation_predictions_sha256" if family == "validation" else "trace_predictions_sha256"
    if entry[kind] != file_hash(route) or entry["split"] != family:
        raise ValueError("Forecast sidecar differs from its original replay")
    signed = args.baseline/clock/relative/"frozen.json"
    if file_hash(signed) != entry["canberra_frozen_sha256"]:
        raise ValueError("Historical forecast does not come from the matched frozen model")
    if family != "validation":
        source = args.baseline/clock/BASELINE_BRANCH[family]/relative/"test_predictions.csv.gz"
        if not entry["original_time_and_value_match"] or entry["original_forecast_sha256"] != file_hash(source):
            raise ValueError("Historical release mismatch")
    else:
        frozen = read_json(signed)
        if any(abs(frozen[score]-entry[score])>1e-9 for score in METRICS):
            raise ValueError("Original validation scores are not reproduced")
    frame = pd.read_csv(route)
    if (not frame.target_end_utc.eq(frame.target_start_utc+3600).all()
            or (frame.history_end_utc>frame.issue_utc).any()
            or (frame.target_start_utc<frame.issue_utc).any()
            or frame.duplicated(list(KEYS)).any()):
        raise ValueError("Invalid interval chronology in signed sidecar")
    return frame


def available_residuals(reference, target, meter_delay_seconds):
    past = reference.loc[reference.truth.notna() & reference.point_clear.ge(MINIMUM_CLEAR)
                         & reference.point_elevation.gt(0)].copy()
    # The 23/25-hour civil day can repeat a target; the last issued forecast is already known
    # when that interval ends. Each measured hour contributes exactly one residual.
    past = past.sort_values(["zone", "target_end_utc", "issue_utc"],kind="stable")
    past = past.drop_duplicates(["zone","target_end_utc"],keep="last")
    output = pd.DataFrame({
        "online_bias_correction":np.zeros(len(target)),
        "online_bias_meter_until_utc":np.full(len(target),-1,dtype=np.int64),
        "online_bias_sample_count":np.zeros(len(target),dtype=np.int64),
        "online_bias_support_days":np.zeros(len(target),dtype=np.int64),
        "online_bias_effective_count":np.zeros(len(target)),
    },index=target.index)
    for site, requested in target.groupby("zone",sort=False):
        completed = past.loc[past.zone.eq(site)]
        end = completed.target_end_utc.to_numpy(dtype=np.int64)
        ratio = (completed.prediction/completed.point_clear).to_numpy()
        errors = ((completed.truth-completed.prediction)/completed.point_clear).clip(-.65,.65).to_numpy()
        observed_days = (end-1)//DAY
        relevant = requested.loc[requested.point_clear.ge(MINIMUM_CLEAR) & requested.point_elevation.gt(0)]
        issues = relevant.issue_utc.to_numpy(dtype=np.int64)
        left = np.searchsorted(end,issues-WINDOW,side="left")
        right = np.searchsorted(end,issues-meter_delay_seconds,side="right")
        output_rows=[]
        for loc, issue, shade, clear, begin, end_ix in zip(
                relevant.index, issues, (relevant.prediction/relevant.point_clear).to_numpy(),
                relevant.point_clear.to_numpy(), left, right):
            span = slice(begin,end_ix)
            similarity = np.maximum(1-np.abs(ratio[span]-shade)/RADIUS, 0.)
            keep = similarity > 0
            count=int(keep.sum())
            dates=len(np.unique(observed_days[span][keep]))
            if count<12 or dates<5:
                continue
            stamps=end[span][keep]
            if stamps[-1]+meter_delay_seconds>issue:
                raise ValueError("An unfinished power interval contributed to the adjustment")
            weights=similarity[keep]*np.exp2(-(issue-stamps)/HALF_LIFE)
            mass=weights.sum()
            neff=mass**2/np.dot(weights,weights)
            if neff<8:
                continue
            delta=np.dot(weights,errors[span][keep])/mass * neff/(neff+SHRINKAGE)
            applied=float(np.clip(delta,-MAX_TRANSMISSION_CHANGE,MAX_TRANSMISSION_CHANGE)*clear)
            output_rows.append((loc,applied,int(stamps[-1]),count,dates,float(neff)))
        if output_rows:
            audit=pd.DataFrame(output_rows,columns=["index",*output.columns]).set_index("index")
            output.loc[audit.index] = audit
    return output


def score(rows, values, clock):
    timezone = "Australia/Sydney" if clock=="local" else "UTC"
    time = pd.to_datetime(rows.target_start_utc,unit="s",utc=True).dt.tz_convert(timezone)
    return Scoring(rows.assign(month=time.dt.year*100+time.dt.month)).metrics(values)


def run_validation(args, clock, horizon, task):
    relative = Path(f"gefcom_task_{task:02d}",horizon)
    validation = trace(args,clock,relative,"validation")
    source = args.trace/clock/relative/"validation.csv.gz"
    output = args.output/clock/relative
    output.mkdir(parents=True,exist_ok=True)
    correction=available_residuals(validation,validation,0)
    is_scored=validation.truth.notna()
    enabled=correction.online_bias_meter_until_utc.ge(0)
    n=int((enabled & is_scored).sum())
    days=validation.loc[enabled & is_scored,"target_start_utc"].floordiv(DAY).nunique()
    candidates=[]
    for weight in WEIGHTS:
        corrected=(validation.prediction+weight*correction.online_bias_correction).clip(-.02,1.1)
        candidates.append({"weight":weight,**score(validation,corrected,clock)})
    best=max(candidates,key=lambda item:(item["rmse_accuracy"],-item["weight"]))
    ref=candidates[0]
    if best["rmse_accuracy"]-ref["rmse_accuracy"]<REGIME_SCORE_GAIN or n<80 or days<12:
        best=ref
    path=output/"validation_candidates.csv"
    pd.DataFrame(candidates).to_csv(path,index=False)
    sources={key:file_hash(value) for key,value in {
        "registration":args.registration,
        "incumbent":args.baseline/clock/relative/"frozen.json",
        "validation_predictions":source,
        "validation_trace_receipt":source.with_name("validation.json"),
        "calibration_source":Path(__file__),
    }.items()}
    save_json(output/"frozen.json",{"candidate":f"online solar power bias {best['weight']:g}",
              **best,"base_rmse_accuracy":ref["rmse_accuracy"],"covered_validation_points":n,
              "covered_validation_days":int(days),"validation_sha256":file_hash(path),"inputs":sources})
    print(clock,horizon,task,"fit",best["weight"],n,days,flush=True)


def outputs(args, clock, horizon, task):
    relative = Path(f"gefcom_task_{task:02d}",horizon)
    key=Path(clock)/relative/"frozen.json"
    lock=args.output/"selection.json"
    chosen=args.output/key
    seal=read_json(lock)
    if len(seal)!=45 or seal[str(key)]!=file_hash(chosen):
        raise ValueError("All calibration options must freeze before scoring")
    frozen=read_json(chosen)
    paths={
        "registration":args.registration,
        "incumbent":args.baseline/clock/relative/"frozen.json",
        "validation_predictions":args.trace/clock/relative/"validation.csv.gz",
        "validation_trace_receipt":args.trace/clock/relative/"validation.json",
        "calibration_source":Path(__file__),
    }
    if ({key:file_hash(value) for key,value in paths.items()}!=frozen["inputs"]
            or file_hash(chosen.parent/"validation_candidates.csv")!=frozen["validation_sha256"]):
        raise ValueError("Frozen online calibration sources changed")
    validation=trace(args,clock,relative,"validation")
    history=trace(args,clock,relative,"history")
    phase_sets=tuple(args.products)
    buffers={"history":0,"official":0,"delay":3600}
    for family in phase_sets:
        current=history if family=="history" else trace(args,clock,relative,family)
        previous=[validation,current] if family=="history" else [validation,history,current]
        outcomes=pd.concat(previous,ignore_index=True)
        offset=buffers[family]
        correction=available_residuals(outcomes,current,offset)
        path=args.baseline/clock/BASELINE_BRANCH[family]/relative/"test_predictions.csv.gz"
        prior=pd.read_csv(path,low_memory=False)
        scored=prior.scored
        if scored.sum()!=len(current):
            raise ValueError("Original prediction window changed")
        check=prior.loc[scored].reset_index(drop=True)
        for field in ("issue_utc","target_start_utc"):
            check[field]=pd.to_datetime(check[field],utc=True,format="mixed").astype("datetime64[s, UTC]").astype("int64")
        for field in KEYS:
            np.testing.assert_array_equal(check[field].to_numpy(),current[field].to_numpy())
        np.testing.assert_allclose(check.prediction,current.prediction,rtol=0,atol=5.0001e-9)
        np.testing.assert_allclose(check.observed,current.truth,rtol=0,atol=5.0001e-9,equal_nan=True)
        raw=prior.prediction.to_numpy().copy()
        amended=(check.prediction+frozen["weight"]*correction.online_bias_correction).clip(-.02,1.1)
        raw[scored.to_numpy()]=amended
        prior["baseline_prediction"]=prior.prediction
        prior["prediction"]=raw
        for field in correction:
            value=correction[field].to_numpy()
            if field=="online_bias_meter_until_utc":
                stamp=pd.Series(pd.NaT,index=prior.index,dtype="datetime64[ns, UTC]")
                stamp.loc[scored]=pd.to_datetime(value,unit="s",utc=True).where(value>=0)
                prior[field]=stamp
            else:
                prior[field]=0.
                prior.loc[scored,field]=value
        issue=pd.to_datetime(prior.issue_utc,utc=True,format="mixed")
        calendar=prior.online_bias_meter_until_utc
        if ((calendar+pd.Timedelta(seconds=offset)>issue).any()
                or (prior.loc[~scored,"baseline_prediction"]!=prior.loc[~scored,"prediction"]).any()):
            raise ValueError("Late measurement used or unscored output changed")
        stage=args.output/clock/BASELINE_BRANCH[family]
        dest=stage/relative
        dest.mkdir(parents=True,exist_ok=True)
        issued=dest/"test_predictions.csv.gz"
        prior.to_csv(issued,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2})
        metrics=score(current,amended,clock)
        registration=file_hash(args.registration)
        signature=file_hash(lock)
        save_json(dest/"test.json",{**metrics,"selection_sha256":signature,"registration_sha256":registration})
        raw_root=args.data/"gefcom2014_solar/Solar"
        if family=="history":
            meter=raw_root/f"Task {task}/train{task}.csv"
        else:
            meter=(raw_root/f"Task {task+1}/train{task+1}.csv" if task<15 else
                   raw_root/"Solution to Task 15/Solution to Task 15.csv")
        if clock=="local":
            verify_civil(dest,meter,signature,registration)
        else:
            audit(stage,args.data,"gefcom",task,horizon,truth_csv=meter)
        eligible=prior.online_bias_meter_until_utc.notna()&prior.observed.notna()&scored
        save_json(dest/"online_bias_audit.json",{
            "held_original_products_and_scoring_windows":True,"completed_meter_only_verified":True,
            "meter_delay_seconds":offset,"frozen_weight":frozen["weight"],
            "paired_prior_forecast_sha256":file_hash(path),"changed_scored_observed":int((
                prior.prediction.ne(prior.baseline_prediction)&prior.observed.notna()&scored).sum()),
            "scored_observed_eligible":int(eligible.sum()),"output_sha256":file_hash(issued),
            "meter_sha256":file_hash(meter),"selection_sha256":signature})
        print(clock,horizon,task,family,metrics["rmse_accuracy"],int(eligible.sum()),flush=True)


def one(work):
    args,clock,horizon,task=work
    if args.phase=="fit":
        run_validation(args,clock,horizon,task)
    elif args.phase=="replay":
        outputs(args,clock,horizon,task)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("trace","baseline","data","registration","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--phase",choices=("fit","seal","replay"),required=True)
    p.add_argument("--products",nargs="+",choices=tuple(BASELINE_BRANCH),default=list(BASELINE_BRANCH))
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    if a.phase=="seal":
        files=[f"{clock}/gefcom_task_{task:02d}/{p}/frozen.json" for task in range(1,16) for clock,p in CASES]
        save_json(a.output/"selection.json",{file:file_hash(a.output/file) for file in files})
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(one,[(a,clock,horizon,task) for task in a.tasks for clock,horizon in CASES]))


if __name__=="__main__":
    main()

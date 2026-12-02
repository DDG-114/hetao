"""Independent checks of online GEFCom forecast pairing and chronological residual support."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLOCKS=(("utc","4h"),("utc","d1"),("local","d1"))
BRANCHES={"history":"", "official":"official_rolling", "delay":"delay_sensitivity"}
KEY=["zone","issue_utc","target_start_utc","target_end_utc","step"]
DAY=86400
CALIBRATION_COLUMNS=["online_bias_correction","online_bias_meter_until_utc","online_bias_sample_count",
                     "online_bias_support_days","online_bias_effective_count"]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def raw_json(path):
    return json.loads(path.read_text())


def read_trace(folder,name):
    return pd.read_csv(folder/f"{name}.csv.gz")


def times(column,missing=-1):
    raw=pd.to_datetime(column,utc=True,format="mixed")
    return raw.astype("datetime64[s, UTC]").astype("int64").where(raw.notna(),missing)


def lookup_samples(rows,support,calibration_delay):
    clock=times(rows.online_bias_meter_until_utc)
    correction=rows.online_bias_correction.to_numpy()
    usable=rows.point_clear.ge(.12)&rows.point_elevation.gt(0)
    selected=[]
    for eligible in (usable&clock.ge(0), usable&clock.lt(0), ~usable):
        ix=np.flatnonzero(eligible)
        selected.extend(ix[np.unique(np.linspace(0,len(ix)-1,min(13,len(ix))).astype(int))] if len(ix) else [])
    valid=support.loc[support.truth.notna()&support.point_elevation.gt(0)&support.point_clear.ge(.12)]
    valid=valid.sort_values(["zone","target_end_utc","issue_utc"],kind="stable").drop_duplicates(
        ["zone","target_end_utc"],keep="last")
    for loc in selected:
        target=rows.iloc[loc]
        if not usable.iloc[loc]:
            assert clock.iloc[loc]==-1 and abs(correction[loc])<1e-12
            continue
        issue=target.issue_utc
        history=valid.loc[valid.zone.eq(target.zone)&valid.target_end_utc.between(issue-28*DAY,issue-calibration_delay)]
        shade=target.prediction/target.point_clear
        distance=abs(history.prediction/history.point_clear-shade)
        usable_history=history.loc[distance.lt(.2)]
        distances=distance.loc[usable_history.index]
        weights=(1-5*distances)*np.exp2(-(issue-usable_history.target_end_utc)/(9*DAY))
        mass=weights.sum()
        count=len(weights)
        neff=mass*mass/(weights**2).sum() if count else 0.
        ndays=((usable_history.target_end_utc-1)//DAY).nunique()
        if count<12 or ndays<5 or neff<8:
            assert clock.iloc[loc]==-1 and abs(correction[loc])<1e-12
            continue
        signed=((usable_history.truth-usable_history.prediction)/usable_history.point_clear).clip(-.65,.65)
        delta=(weights*signed).sum()/mass*neff/(neff+24)
        expect=np.clip(delta,-.16,.16)*target.point_clear
        assert abs(expect-correction[loc])<5.0001e-9
        assert target.online_bias_sample_count==count and target.online_bias_support_days==ndays
        assert abs(target.online_bias_effective_count-neff)<5.001e-9
        assert clock.iloc[loc]==usable_history.target_end_utc.max()
        assert (usable_history.issue_utc<issue).all()
    return len(selected)


def verify(args, task, clock, horizon):
    rel=Path(f"gefcom_task_{task:02d}",horizon)
    history=args.trace/clock/rel
    current_root=args.root/clock/rel
    setting=raw_json(current_root/"frozen.json")
    val=read_trace(history,"validation")
    archive=read_trace(history,"history")
    seen=[]
    details=[]
    for branch,code in BRANCHES.items():
        folder=args.root/clock/code/rel
        parent=args.baseline/clock/code/rel
        path=folder/"test_predictions.csv.gz"
        old=parent/"test_predictions.csv.gz"
        base=pd.read_csv(old,low_memory=False)
        candidate=pd.read_csv(path,low_memory=False)
        untouched=list(base.columns.difference(["prediction"]))
        pd.testing.assert_frame_equal(candidate[untouched],base[untouched],check_dtype=False,check_exact=True)
        np.testing.assert_array_equal(candidate.baseline_prediction,base.prediction)
        scored=base.scored
        issue=times(candidate.issue_utc)
        known=times(candidate.online_bias_meter_until_utc)
        extra=3600 if branch=="delay" else 0
        eligible=known.ge(0)
        assert eligible[~scored].sum()==0
        assert known.loc[eligible].add(extra).le(issue[eligible]).all()
        assert candidate.prediction[~scored|~eligible].equals(base.prediction[~scored|~eligible])
        estimate=np.clip(base.prediction+setting["weight"]*candidate.online_bias_correction,-.02,1.1)
        np.testing.assert_allclose(estimate,candidate.prediction,atol=1e-8,rtol=0)
        compared=candidate.loc[scored].reset_index(drop=True)
        current=archive if branch=="history" else read_trace(history,branch)
        for field in KEY:
            expected=times(compared[field]) if field.endswith("_utc") else compared[field]
            np.testing.assert_array_equal(expected,current[field])
        prep=pd.concat([val,current] if branch=="history" else [val,archive,current],ignore_index=True)
        support=current.join(compared[CALIBRATION_COLUMNS])
        sampled=lookup_samples(support,prep,extra)
        checked=raw_json(folder/"online_bias_audit.json")
        assert checked["paired_prior_forecast_sha256"]==sha(old) and checked["output_sha256"]==sha(path)
        assert checked["meter_delay_seconds"]==extra
        assert raw_json(folder/"audit.json")["raw_truth_verified"]
        month=pd.to_datetime(compared.target_start_utc,utc=True,format="mixed")
        if clock=="local": month=month.dt.tz_convert("Australia/Sydney")
        for zone,group in compared.loc[compared.observed.notna()].groupby("zone"):
            for mo,g in group.groupby(month.dt.strftime("%Y-%m")):
                ref=np.mean((g.baseline_prediction-g.observed)**2)
                pred=np.mean((g.prediction-g.observed)**2)
                details.append({"clock":clock,"horizon":horizon,"branch":branch,"task":task,"station":zone,
                                "month":mo,"points":len(g),"before":100*(1-np.sqrt(ref)),
                                "after":100*(1-np.sqrt(pred))})
        useful=scored&eligible&candidate.observed.notna()
        changes=int((candidate.prediction.ne(base.prediction)&useful).sum())
        seen.append({"task":task,"clock":clock,"horizon":horizon,"branch":branch,
            "new_sha256":sha(path),"incumbent_sha256":sha(old),"sampled_residual_recomputations":sampled,
            "meter_delay_seconds":extra,"all_off_support_exact":True,"changed_observed_points":changes,
            "verified_eligible_measurements":int(useful.sum()),"observed":int((scored&candidate.observed.notna()).sum())})
    return seen,details


def interval(values):
    g=np.random.default_rng(1935)
    origin=g.integers(0,len(values),size=(5000,(len(values)+2)//3))
    draw=(origin[:,:,None]+np.arange(3))%len(values)
    statistic=values[draw.reshape((5000,-1))[:,:len(values)]].mean(axis=1)
    return np.quantile(statistic,[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","baseline","trace","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    all_cases=[]; station_months=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures=[pool.submit(verify,a,i,c,h) for i in range(1,16) for c,h in CLOCKS]
        for future in futures:
            checks,metrics=future.result()
            all_cases.extend(checks)
            station_months.extend(metrics)
    results=pd.DataFrame(station_months)
    official=results.loc[results.branch.ne("history")]
    summary=[]
    for keys,group in official.groupby(["branch","clock","horizon"],sort=True):
        assert len(group)==45
        rmse=group.groupby("task")[["before","after"]].mean().sort_index()
        change=rmse.after-rmse.before
        branch,clock,horizon=keys
        src=[r for r in all_cases if (r["branch"],r["clock"],r["horizon"])==keys]
        summary.append({"branch":branch,"clock":clock,"horizon":horizon,
                        "rmse_accuracy":rmse.mean().to_dict(),"delta_pp":change.mean(),
                        "paired_95_pct_pp":interval(change.to_numpy()),"months_at_95":int(rmse.after.ge(95).sum()),
                        "months_improved":int(change.gt(0).sum()),"eligible":sum(r["verified_eligible_measurements"] for r in src),
                        "changed":sum(r["changed_observed_points"] for r in src)})
    csv=a.output/"station_months.csv"
    results.to_csv(csv,index=False)
    (a.output/"paired.json").write_text(json.dumps({"paired_cases":len(all_cases),
        "selection_sha256":sha(a.root/"selection.json"),"station_months_sha256":sha(csv),
        "cases":all_cases,"formal":summary},indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()

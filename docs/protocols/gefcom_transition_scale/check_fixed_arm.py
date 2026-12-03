"""Audit fixed half-transition exports against original meters and paired forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paired import CASES, EXTRA, digest, epochs, independent_taf, init_taf
from check_prequential_tail import raw_meter

KEYS=("zone","issue_utc","target_start_utc","target_end_utc","step")
BRANCHES=(("official","official_rolling"),("delay","delay_sensitivity"))
NAMES=("fixed","online","calendar","previous_tail","published","best_frozen")


def read(path):
    return json.loads(path.read_text())


def an_integer(frame):
    points=frame.copy()
    for k in KEYS[1:4]:
        points[k]=epochs(points[k])
    return points


def check(item):
    a,spec,manifest,original_receipt,taf,stage,branch,clock,product,task=item
    rel=Path(clock)/branch/f"gefcom_task_{task:02d}"/product
    case=f"{stage}/{clock}/{product}/{task}"
    proof=original_receipt["cases"][case]
    path=a.run/rel
    src="test_predictions.csv.gz"
    trial=path/src
    window=a.calendar/rel
    p_online=a.release/"evidence/online_bias"/rel/src
    p_tail=a.release/"evidence/prequential_tail"/rel/src
    p_calendar=window/src
    p_weather=window/"transition_scale_trace.csv.gz"
    described=path/"fixed_arm_audit.json"
    exporter=read(described)
    signature=digest(trial)
    compare_sha=(digest(p_online),digest(p_calendar),digest(p_tail),digest(p_weather))
    if compare_sha!=tuple(proof[k] for k in ("exact_online_sha256","forecast_sha256","exact_prior_tail_sha256","weather_trace_sha256")):
        raise ValueError("Input exact existing formal diagnostics do not match the issued pair record")
    receipt_id=manifest["cases"][str(rel)]
    if digest(described)!=receipt_id or exporter["forecast_sha256"]!=signature:
        raise ValueError("Fixed-arm full forecast or receipt differs from the export manifest")
    if exporter["fixed_arm_spec_sha256"]!=manifest["fixed_arm_spec_sha256"]:
        raise ValueError("Fixed-arm rule changed during export")
    scorecard=read(path/"test.json")
    if (scorecard["selection_sha256"]!=spec["calendar_selection_sha256"] or scorecard["fixed_arm_spec_sha256"]!=manifest["fixed_arm_spec_sha256"]
        or scorecard["validation_selected_for_this_export"] or scorecard["fixed_arm"]!="transition_half"):
        raise ValueError("Export presents a fixed comparison as a newly chosen outcome")
    w,inc,z,old=[pd.read_csv(p,low_memory=False) for p in (trial,p_online,p_calendar,p_tail)]
    if any(not inc[k].equals(w[k]) for k in inc if k!="prediction"):
        raise ValueError("Fixed arm changed non-prediction data from its exact full online parent")
    if not all(inc[k].equals(other[k]) for other in (z,old) for k in (*KEYS,"observed","capacity","scored")):
        raise ValueError("Original score mask or observed data not common to all named comparators")
    current={"online":inc.prediction,"calendar":z.prediction,"previous_tail":old.prediction}
    name=f"{clock}/{product}"
    published=spec["published_comparator"][name]
    preferred=spec["best_frozen_before_fixed"][stage][name]
    for key,expected in (("online",inc.prediction),("calendar",z.prediction),("prior_tail",old.prediction),
                         ("published",current[published]),("best_frozen",current[preferred])):
        if not w[f"fixed_{key}_prediction"].equals(expected):
            raise ValueError("Signed reporting comparator changed its exact row prediction")
    original=an_integer(inc)
    is_scored=(original.step.eq(4) if product=="4h" else original.step.le(24)).to_numpy()
    horizon=4 if product=="4h" else 72
    issue,start,end=[original[k].to_numpy() for k in KEYS[1:4]]
    if (not np.array_equal(is_scored,w.scored) or not original.groupby(["zone","issue_utc"]).step.size().eq(horizon).all()
            or original.duplicated(["zone","issue_utc","step"]).any() or not original.capacity.eq(1).all()
            or not np.array_equal(start,issue+(original.step.to_numpy()-1+int(product=="d1"))*3600)
            or not np.array_equal(end,start+3600) or not w.prediction[~is_scored].equals(inc.prediction[~is_scored])):
        raise ValueError("Fixed output changed full forecast horizon, official interval, or any unscored lead")
    lookup=original.loc[is_scored].reset_index(drop=True)
    trace=pd.read_csv(p_weather,usecols=[*KEYS,"forecast_online","forecast_transition","forecast_transition_half","transition_eligible"])
    if not all(trace[k].equals(lookup[k]) for k in KEYS) or not lookup.prediction.equals(trace.forecast_online):
        raise ValueError("Fixed arm cannot be matched to issued forecast geometry")
    picked=w.prediction[is_scored].reset_index(drop=True)
    if (not picked.equals(trace.forecast_transition_half) or not np.allclose(picked,(trace.forecast_online+trace.forecast_transition)/2,rtol=0,atol=1.06e-8)
            or not picked[~trace.transition_eligible].equals(trace.forecast_online[~trace.transition_eligible])):
        raise ValueError("Fixed arm is not exactly the prespecified half of the archived correction")
    if product=="d1":
        tz="Australia/Sydney" if clock=="local" else "UTC"
        civil=pd.to_datetime(start[original.step.eq(1)],unit="s",utc=True).tz_convert(tz)
        if not ((civil.hour==0)&(civil.minute==0)).all():
            raise ValueError("Product day-ahead phase drifted from original issue calendar")
    delays={"shortwave_current_cycle_utc":12*3600,"shortwave_prior_cycle_utc":18*3600,
            "interval_current_cycle_utc":12*3600,"interval_prior_cycle_utc":18*3600,"interval_centered_cycle_utc":12*3600,
            "point_received_utc":0,"point_old_received_utc":6*3600,"six_file_utc":0,"six_prior_file_utc":6*3600,
            "ir_scan_utc":90*60,"radar_last_source_end_utc":30*60,"online_bias_meter_until_utc":3600 if stage=="delay" else 0}
    for key,wait in delays.items():
        known=epochs(w[key])
        if ((known>=0)&(known+wait>issue)).any():
            raise ValueError(f"A source outruns the pre-registered publication buffer: {key}")
    if not np.array_equal(epochs(w.interval_target_end_utc),(start//21600+1)*21600):
        raise ValueError("Original CFS native six-hour target window changed")
    taf_lag=180 if stage=="delay" else 60
    observed=np.column_stack([*[epochs(w[k]) for k in EXTRA["taf"][:-1]],w[EXTRA["taf"][-1]]])
    if not np.array_equal(observed,independent_taf(issue,start,end,taf_lag,taf)):
        raise ValueError("Original TAF archive clock/value eligibility cannot reproduce exported issues")
    meter=a.data/"gefcom2014_solar/Solar"
    meter=(meter/f"Task {task+1}"/f"train{task+1}.csv" if task<15 else meter/"Solution to Task 15"/"Solution to Task 15.csv")
    if digest(meter)!=exporter["meter_sha256"]:
        raise ValueError("Signed original raw meter input changed after scoring")
    truth=raw_meter(meter,original)
    if not np.allclose(truth,w.observed,atol=1e-7,rtol=0,equal_nan=True):
        raise ValueError("Full exported labels disagree with independent raw hour-ending meter replay")
    usable=is_scored&np.isfinite(truth)
    tz="Australia/Sydney" if clock=="local" else "UTC"
    month=pd.DatetimeIndex(pd.to_datetime(start[usable],unit="s",utc=True)).tz_convert(tz).strftime("%Y-%m")
    model=w[["prediction","fixed_online_prediction","fixed_calendar_prediction","fixed_prior_tail_prediction","fixed_published_prediction","fixed_best_frozen_prediction"]].to_numpy()[usable]
    error=(model-truth[usable,None])/original.capacity.to_numpy()[usable,None]
    source=pd.DataFrame(error**2,columns=NAMES).assign(zone=original.zone.to_numpy()[usable],month=month)
    group=source.groupby(["zone","month"])
    grade=100*(1-np.sqrt(group.mean()))
    grade["points"]=group.size()
    if abs(grade.fixed.groupby("zone").mean().mean()-scorecard["rmse_accuracy"])>1e-5:
        raise ValueError("Fixed-arm reported score disagrees with independent original meter scoring")
    rows=grade.reset_index().assign(stage=stage,clock=clock,product=product,task=task,
                                    published_comparator=published,best_frozen_before_fixed=preferred).to_dict("records")
    changed=is_scored & (w.prediction.to_numpy()!=inc.prediction.to_numpy())
    proof={"rows":len(w),"scoring_rows":int(is_scored.sum()),"observed_scoring_rows":int(usable.sum()),
           "unscored_rows_preserved":int((~is_scored).sum()),"scored_rows_changed":int(changed.sum()),
           "scored_observed_rows_changed":int((changed&usable).sum()),"forecast_sha256":signature,
           "online_sha256":compare_sha[0],"calendar_sha256":compare_sha[1],"prequential_sha256":compare_sha[2],
           "previous_weather_trace_sha256":compare_sha[3],"meter_sha256":digest(meter),"published_comparator":published,
           "best_frozen_before_fixed":preferred,"taf_delay_minutes":taf_lag,"incumbent_meter_delay_seconds":delays["online_bias_meter_until_utc"]}
    return case,proof,rows


def aggregate(table):
    draw=(np.random.default_rng(114).integers(0,15,(10000,5,1))+np.arange(3))%15
    draw=draw.reshape(10000,15)
    product=[]
    for (stage,clock,form),group in table.groupby(["stage","clock","product"],sort=False):
        by=group.groupby(["task","zone"])[list(NAMES)].mean().groupby("task").mean()
        if not np.array_equal(by.index,np.arange(1,16)):
            raise ValueError("Independent fixed arm score did not retain every original month")
        pairs={}
        for k in NAMES[1:]:
            delta=(by.fixed-by[k]).to_numpy()
            pairs[f"fixed_minus_{k}"]={"delta_pp":float(delta.mean()),"month_wins":int((delta>0).sum()),
                "95pct_circular_3month_block":np.quantile(delta[draw].mean(axis=1),[.025,.975]).tolist()}
        product.append({"stage":stage,"clock":clock,"product":form,"months":len(by),"observed":int(group.points.sum()),
                        "scores":by.mean().to_dict(),"months_at_95":int(by.fixed.ge(95).sum()),"paired":pairs,
                        "published_comparator_family":group.published_comparator.iloc[0],"best_frozen_before_fixed_family":group.best_frozen_before_fixed.iloc[0]})
    return product


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","release","calendar","calendar-receipt","data","spec","taf","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    if (a.run.parent/"run.exit").read_text().strip()!="0":
        raise ValueError("Wait for all fixed-arm exports before recording proof")
    manifest=read(a.run/"fixed_arm_manifest.json")
    pop=read(a.spec)
    upstream=read(a.calendar_receipt)
    if (manifest["policy"]!="fixed_pretest_arm" or len(manifest["cases"])!=90 or manifest["fixed_arm_spec_sha256"]!=digest(a.spec)
            or digest(a.calendar_receipt)!=pop["calendar_paired_sha256"] or digest(a.calendar/"selection.json")!=pop["calendar_selection_sha256"]):
        raise ValueError("Predeclared fixed experiment not tied to frozen source selection")
    taf=init_taf(a.taf)
    work=[(a,pop,manifest,upstream,taf,s,b,c,h,t) for s,b in BRANCHES for c,h in CASES for t in range(1,16)]
    cases,points={},[]
    with ThreadPoolExecutor(max_workers=6) as jobs:
        for key,proof,rows in jobs.map(check,work):
            cases[key]=proof
            points.extend(rows)
            if len(cases)%15==0:
                print(key,len(cases),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    table=pd.DataFrame(points)
    out=a.output/"fixed_arm_station_months.csv"
    table.to_csv(out,index=False,float_format="%.8f")
    stats=aggregate(table)
    for product in stats:
        reference=next(x for x in upstream["results"] if (x["scope"],x["stage"],x["clock"],x["product"])==("official_all",product["stage"],product["clock"],product["product"]))
        for new,old in (("fixed","transition_half"),("online","online"),("calendar","frozen"),("previous_tail","previous_tail")):
            if abs(product["scores"][new]-reference["score"][old])>1e-7:
                raise ValueError("Full fixed-arm score differs from previously archived preregistered candidate or paired baseline")
    answer={"fixed_arm":"transition_half","formal_cases":len(cases),"exact_parent_calendar_selection_sha256":pop["calendar_selection_sha256"],
            "fixed_spec_sha256":digest(a.spec),"manifest_sha256":digest(a.run/"fixed_arm_manifest.json"),"station_month_sha256":digest(out),
            "calendar_pair_audit_sha256":digest(a.calendar_receipt),"cases":cases,"scores":stats}
    (a.output/"fixed_arm_paired.json").write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

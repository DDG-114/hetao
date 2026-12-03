"""Export the registered half-transition candidate without changing calendar selection."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.audit import audit
from open_solar.civil_day import verify as verify_civil
from open_solar.gefcom_point_cfs import CASES
from open_solar.run import Scoring, file_hash, save_json

KEYS = ("zone","issue_utc","target_start_utc","target_end_utc","step")
BRANCHES = (("official","official_rolling"),("delay","delay_sensitivity"))
REFERENCE = None


def read(path):
    return json.loads(path.read_text())


def epoch(series):
    return pd.to_datetime(series,format="mixed",utc=True).astype("datetime64[s, UTC]").astype("int64").to_numpy()


def raw_meter(data, task):
    solar=data/"gefcom2014_solar/Solar"
    if task<15:
        return solar/f"Task {task+1}/train{task+1}.csv"
    return solar/"Solution to Task 15/Solution to Task 15.csv"


def export_case(item):
    args,stage,branch,clock,product,task=item
    spec,seal,family,arm_hash=REFERENCE
    rel=Path(clock)/branch/f"gefcom_task_{task:02d}"/product
    calendar=args.calendar/rel
    archived=family[f"{stage}/{clock}/{product}/{task}"]
    calendar_product=calendar/"test_predictions.csv.gz"
    online_path=args.release/"evidence/online_bias"/rel/"test_predictions.csv.gz"
    tail_path=args.release/"evidence/prequential_tail"/rel/"test_predictions.csv.gz"
    sources={"calendar_forecast":file_hash(calendar_product),"online_forecast":file_hash(online_path),"previous_tail_forecast":file_hash(tail_path)}
    for key,label in (("calendar_forecast","forecast_sha256"),("online_forecast","exact_online_sha256"),("previous_tail_forecast","exact_prior_tail_sha256")):
        if sources[key]!=archived[label]:
            raise ValueError(f"Signed previous formal forecast changed {key} at {rel}")
    frozen_key=f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"
    frozen=args.calendar/frozen_key
    sources["calendar_fit"]=file_hash(frozen)
    if sources["calendar_fit"]!=seal[frozen_key]:
        raise ValueError("Original candidate paths cannot be exported under a changed fit")
    fixed_input=calendar/"transition_scale_trace.csv.gz"
    sources["already_frozen_candidate_trace"]=file_hash(fixed_input)
    if sources["already_frozen_candidate_trace"]!=archived["weather_trace_sha256"]:
        raise ValueError("Previous fixed model candidate trace changed")
    archives=[pd.read_csv(p,low_memory=False) for p in (online_path,calendar_product,tail_path)]
    online,selected,prior_tail=archives
    same=(*KEYS,"scored","capacity","observed")
    if any(not all(online[k].equals(f[k]) for k in same) for f in archives[1:]):
        raise ValueError("Original observed, target chronology or mask differs from signed comparators")
    scored=online.scored.to_numpy()
    original=online.loc[scored].reset_index(drop=True)
    fields=[*KEYS,"forecast_online","forecast_transition","forecast_transition_half","forecast_geometry_half","transition_eligible"]
    trace=pd.read_csv(fixed_input,usecols=fields)
    for key in ("issue_utc","target_start_utc","target_end_utc"):
        original[key]=epoch(original[key])
    if not all(original[k].equals(trace[k]) for k in KEYS) or not trace.forecast_online.equals(original.prediction):
        raise ValueError("Existing fixed half candidate does not share exact scored parent rows")
    if (not np.allclose(trace.forecast_transition_half,0.5*(trace.forecast_online+trace.forecast_transition),rtol=0,atol=1.05e-8)
            or not trace.forecast_transition_half[~trace.transition_eligible].equals(trace.forecast_online[~trace.transition_eligible])):
        raise ValueError("Signed fixed candidate does not apply exactly the registered half correction and fallback")
    scorepart=online.prediction.to_numpy(copy=True)
    scorepart[scored]=trace.forecast_transition_half
    family_name={"online":online.prediction,"calendar":selected.prediction,"previous_tail":prior_tail.prediction}
    key=f"{clock}/{product}"
    published=spec["published_comparator"][key]
    earlier_best=spec["best_frozen_before_fixed"][stage][key]
    online["fixed_online_prediction"]=online.prediction
    online["fixed_calendar_prediction"]=selected.prediction
    online["fixed_prior_tail_prediction"]=prior_tail.prediction
    online["fixed_published_prediction"]=family_name[published]
    online["fixed_best_frozen_prediction"]=family_name[earlier_best]
    online["prediction"]=scorepart
    folder=args.output/rel
    folder.mkdir(parents=True,exist_ok=True)
    rendered=folder/"test_predictions.csv.gz"
    online.to_csv(rendered,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2})
    timezone="Australia/Sydney" if clock=="local" else "UTC"
    dates=pd.to_datetime(original.target_start_utc,unit="s",utc=True).dt.tz_convert(timezone)
    frame=pd.DataFrame({"zone":original.zone,"truth":original.observed,"month":dates.dt.year*100+dates.dt.month})
    score=Scoring(frame).metrics(trace.forecast_transition_half)
    check=folder/"test.json"
    original_seal=spec["calendar_selection_sha256"]
    original_reg=spec["transition_registration_sha256"]
    save_json(check,{**score,"selection_sha256":original_seal,"registration_sha256":original_reg})
    meter=raw_meter(args.data,task)
    if clock=="local":
        audited=verify_civil(folder,meter,original_seal,original_reg)
    else:
        audited=audit(args.output/clock/branch,args.data,"gefcom",task,product,truth_csv=meter)
    save_json(check,{**read(check),"fixed_arm_spec_sha256":arm_hash,"fixed_arm":"transition_half","validation_selected_for_this_export":False})
    receipt={"fixed_arm_spec_sha256":arm_hash,"previous_calendar_fit_sha256":sources["calendar_fit"],"sources":sources,
             "published_comparator":published,"best_frozen_before_fixed":earlier_best,"meter_sha256":file_hash(meter),
             "format_steps":4 if product=="4h" else 72,"scored_rows":int(scored.sum()),"observed_scored":int(original.observed.notna().sum()),
             "applied_original_scored_values":True,"unscored_policy":"exact_online_bias","forecast_sha256":file_hash(rendered)}
    save_json(folder/"fixed_arm_audit.json",receipt)
    print(stage,clock,product,task,audited["rmse_accuracy"],flush=True)
    return str(rel),file_hash(folder/"fixed_arm_audit.json")


def main():
    global REFERENCE
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data","release","calendar","calendar-receipt","transition-registration","spec","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=8)
    args=parser.parse_args()
    spec=read(args.spec)
    archive=read(args.calendar_receipt)
    reg=read(args.transition_registration)
    seal_path=args.calendar/"selection.json"
    seal=read(seal_path)
    if (spec["arm_id"]!="transition_half" or spec["arm_id"] not in reg["selection"]["candidate_order"]
            or file_hash(args.transition_registration)!=spec["transition_registration_sha256"]
            or file_hash(seal_path)!=spec["calendar_selection_sha256"] or len(seal)!=45
            or file_hash(args.calendar_receipt)!=spec["calendar_paired_sha256"] or archive["formal_verified"]!=90
            or file_hash(args.release/"evidence/online_bias/selection.json")!=spec["online_selection_sha256"]
            or file_hash(args.release/"references/prequential_tail/tail_paired.json")!=spec["previous_tail_paired_sha256"]):
        raise ValueError("Original arm, selection or formal pair audit does not match fixed export request")
    signature=file_hash(args.spec)
    REFERENCE=spec,seal,archive["cases"],signature
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        order=[(args,s,b,c,h,t) for s,b in BRANCHES for c,h in CASES for t in range(1,16)]
        records=dict(pool.map(export_case,order))
    if file_hash(seal_path)!=spec["calendar_selection_sha256"]:
        raise ValueError("Calendar-selected outcomes changed during independent fixed-arm export")
    save_json(args.output/"fixed_arm_manifest.json",{"policy":"fixed_pretest_arm","fixed_arm":"transition_half","registered_parent_selection_sha256":spec["calendar_selection_sha256"],
                                                   "fixed_arm_spec_sha256":signature,"calendar_pair_audit_sha256":spec["calendar_paired_sha256"],
                                                   "registered_candidate_runtime_sha256":file_hash(Path(__file__)),"cases":records})


if __name__=="__main__":
    main()

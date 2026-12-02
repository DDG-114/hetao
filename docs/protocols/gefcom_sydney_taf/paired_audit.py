"""Independently audit Sydney conditional gates, prior Canberra equality and paired scores."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.data import sun_position
from paired import CASES, LOCATIONS, ROW_KEYS, INTERVAL, SHORTWAVE, STAGES, digest, epochs, independent_taf, init_taf

COLUMNS = ("release","issued","start","end")
FEATURES=("prediction","point_prediction","proxy_prediction","operational_prediction")
TAF=COLUMNS+("original_source_row",)
GATE_FIELDS=("canberra_gate_wind_e","canberra_gate_wind_n","sydney_daylight","sydney_sector_daylight","sydney_gate")
MODELS=("sydney_frozen","canberra_frozen","sydney_matched","canberra_matched","base_cfs","perfect_gate_only_canberra")
DELTA=(("sydney_frozen","canberra_frozen"),("sydney_matched","canberra_matched"))
CTRL_FILE="sydney_yscb_control.joblib"
BASE_CONTROL="taf_at_station.joblib"


def get(path):
    return json.loads(path.read_text())


def archived_weather(folder,filename):
    path=folder/filename
    receipt=get(folder/"source.json")
    archive=init_taf(path)
    with np.load(path,allow_pickle=False) as f:
        archive_data={k:f[k] for k in ("base_offsets","base_time","base_weather","fields","source_rows","hashes")}
    if digest(path)!=receipt["npz_sha256"] or digest(folder/receipt["raw_file"])!=receipt["raw_sha256"]:
        raise ValueError("Independent weather replay does not share signed original source")
    row_keys=archive_data["source_rows"]
    if len(np.unique(row_keys))!=len(row_keys):
        raise ValueError("Expected one unique original index per issued bulletin")
    ix={int(k):i for i,k in enumerate(row_keys)}
    return archive,archive_data,ix


def per_hour(issued,starts,lag,archive):
    finite=independent_taf(issued,starts,starts+3600,lag,archive[0])
    data=archive[1]
    fields=list(data["fields"][:data["base_weather"].shape[1]])
    weather=np.full((len(issued),len(fields)),np.nan,dtype=np.float32)
    for rid in np.unique(finite[:,-1]):
        if rid<0:
            continue
        row=archive[2][rid]
        start,end=data["base_offsets"][row:row+2]
        idx=np.flatnonzero(finite[:,-1]==rid)
        stamp=np.searchsorted(data["base_time"][start:end],starts[idx]+1800,side="right")-1
        if start==end or (stamp<0).any():
            raise ValueError("Cannot locate prevailing state in source bulletin")
        weather[idx]=data["base_weather"][start+stamp]
    return finite,{key:weather[:,fields.index(key)] for key in ("cloud_reported","wind_e","wind_n")}


def output(root,branch,clock,task,product):
    return root/clock/branch/f"gefcom_task_{task:02d}"/product


def astamps(frame,prefix):
    return np.column_stack([*[epochs(frame[f"{prefix}_{k}_utc"]) for k in COLUMNS],frame[f"{prefix}_original_source_row"]])


def paired_case(arg):
    root,prev,canberra,sydney,registration,branch,clock,task,product,freeze,prior_seal,current_seal=arg
    dest = output(root,STAGES[branch],clock,task,product)
    old = output(prev,STAGES[branch],clock,task,product)
    paired=(*ROW_KEYS,*SHORTWAVE,*INTERVAL,*[f"taf_{k}_utc" for k in COLUMNS],"taf_original_source_row")
    src = "test_predictions.csv.gz"
    archive=pd.read_csv(old/src,usecols=[*paired,*FEATURES])
    frame=pd.read_csv(dest/src,usecols=[*paired,*FEATURES,"canberra_frozen_prediction",
        *[f"sydney_{k}_utc" for k in COLUMNS],"sydney_original_source_row",*GATE_FIELDS])
    if not all(frame[k].equals(archive[k]) for k in (*paired,"operational_prediction")):
        raise ValueError("Same weather/target/truth bundle changed")
    if not np.array_equal(frame.proxy_prediction,archive.point_prediction) or not np.array_equal(frame.canberra_frozen_prediction,archive.prediction):
        raise ValueError("Prior matching or frozen Canberra forecasts are not exactly paired")
    gate=frame.sydney_gate.to_numpy()
    if not np.array_equal(frame.prediction[~gate],archive.prediction[~gate]) or not np.array_equal(frame.point_prediction[~gate],frame.proxy_prediction[~gate]):
        raise ValueError("Sydney changed an ineligible forecast")
    candidate=archive.prediction+freeze["sydney_weight"]*(frame.point_prediction-frame.proxy_prediction)
    check=np.where(gate,candidate.clip(-.02,1.1),archive.prediction)
    if not np.allclose(check,frame.prediction,rtol=0,atol=2.1e-8):
        raise ValueError("Preregistered frozen Sydney correction weight differs")
    for folder,signature in ((old,prior_seal),(dest,current_seal)):
        if get(folder/"test.json")["selection_sha256"]!=signature:
            raise ValueError("Test export refers to a different validation freeze")
    lag = registration["forecast_clocks"]["sensitivity_taf_delay_minutes" if branch=="delay_sensitivity" else "main_taf_delay_minutes"]
    issued,starts,ends=[epochs(frame[key]) for key in ("issue_utc","target_start_utc","target_end_utc")]
    assert np.array_equal(ends,starts+3600)
    can_stamps,can_vals=per_hour(issued,starts,lag,canberra)
    syd_stamps,syd_vals=per_hour(issued,starts,lag,sydney)
    if not np.array_equal(cat:=astamps(frame,"taf"),can_stamps) or not np.array_equal(astamps(frame,"sydney"),syd_stamps):
        raise ValueError(f"Native Canberra or Sydney time changed: {dest}")
    for component in ("wind_e","wind_n"):
        if not np.allclose(can_vals[component],frame[f"canberra_gate_{component}"],equal_nan=True,atol=5.02e-9,rtol=0):
            raise ValueError("Canberra gate wind values differ from their original issued prevailing record")
    east,north=can_vals["wind_e"],can_vals["wind_n"]
    bearing=np.degrees(np.arctan2(-east,-north))%360
    separation=np.abs((bearing-registration["source"]["airport_bearing_from_canberra_deg"]+180)%360-180)
    daylight=np.full(len(frame),False)
    target=pd.to_datetime(starts,unit="s",utc=True)
    for zone,coords in LOCATIONS.items():
        on=frame.zone.eq(zone).to_numpy()
        daylight[on]=sun_position(target[on],3600,*coords)[2]>0
    rule=registration["direction_rule"]
    sector=(daylight & (bearing>=rule["airport_forecast_wind_from_min_deg"]) & (bearing<rule["airport_forecast_wind_from_max_exclusive_deg"])
            & (separation<=rule["max_angular_separation_from_source_deg"]) & (np.hypot(east,north)>=rule["minimum_forecast_wind_kt"]))
    gate_replay=sector & np.isfinite(syd_vals["cloud_reported"])
    for key,value in (("sydney_daylight",daylight),("sydney_sector_daylight",sector),("sydney_gate",gate_replay)):
        if not np.array_equal(frame[key],value):
            raise ValueError(f"Geography and native weather cannot reconstruct exact exported gate {key}")
    actual=frame.scored.to_numpy() & np.isfinite(frame.observed)
    evidence=get(dest/"band_audit.json")
    if evidence["sydney_gated_observed"]!=int((gate&actual).sum()) or evidence["sydney_daily_sector_observed"]!=int((sector&actual).sum()):
        raise ValueError("Gate count differs from official export verification")
    pred=np.column_stack([frame[k] for k in ("prediction","canberra_frozen_prediction","point_prediction","proxy_prediction","operational_prediction")])
    sq=((pred-frame.observed.to_numpy()[:,None])/frame.capacity.to_numpy()[:,None])**2
    if not np.isfinite(sq[actual]).all():
        raise ValueError("The original official scoring mask contains missing model forecasts")
    # Diagnostic only: use perfect values on the fixed gate, keep the Canberra
    # errors everywhere else, and retain the unchanged official score denominator.
    sq=np.column_stack([sq,np.where(gate,0.,sq[:,1])])
    dates=target.tz_convert("Australia/Sydney" if clock=="local" else "UTC").strftime("%Y-%m")
    records=[]
    for name,in_scope in (("official_all",actual),("available_sector_daylight",actual&gate),("sector_daylight",actual&sector)):
        which=pd.DataFrame(sq[in_scope],columns=MODELS).assign(zone=frame.zone.to_numpy()[in_scope],month=dates[in_scope])
        grouping=which.groupby(["zone","month"])
        rmse=100*(1-np.sqrt(grouping.mean()))
        rmse["points"]=grouping.size()
        if name=="official_all" and abs(rmse.sydney_frozen.groupby("zone").mean().mean()-get(dest/"audit.json")["rmse_accuracy"])>1e-5:
            raise ValueError("Reconstructed result disagrees with official station/month averaging")
        records.extend(rmse.reset_index().assign(task=task,branch=branch,clock=clock,product=product,scope=name).to_dict("records"))
    evidence={"forecast_output_sha256":digest(dest/src),"prior_forecast_sha256":digest(old/src),"observed":int(actual.sum()),
              "gate_rows":int((gate&actual).sum()),"sector_rows":int((sector&actual).sum()),
              "daylight_rows":int((daylight&actual).sum()),"changed_observed_rows":int((actual&(frame.prediction!=archive.prediction)).sum()),
              "canberra_sse":float(sq[actual,1].sum()),"canberra_sse_on_gate":float(sq[actual&gate,1].sum()),
              "rows_canberra_source":int((actual&(cat[:,0]>=0)).sum()),"rows_sydney_source":int((actual&(syd_stamps[:,0]>=0)).sum())}
    return f"{branch}/{clock}/{product}/{task}",evidence,records


def fit_receipts(root,prior):
    new_seal=get(root/"selection.json")
    before=get(prior/"selection.json")
    rows={}
    if len(new_seal)!=45 or set(new_seal)!=set(before):
        raise ValueError("All 45 branches must be sealed before prediction")
    for key,sig in new_seal.items():
        new=root/key
        prev=prior/key
        if digest(new)!=sig or digest(prev)!=before[key]:
            raise ValueError("Stored validation freeze changed")
        cfg,old=get(new),get(prev)
        if cfg["models"][CTRL_FILE]!=old["models"][BASE_CONTROL] or cfg["inputs"]["sydney_paired_canberra_freeze"]!=before[key]:
            raise ValueError("Earlier same-specification control model digest differs")
        val=new.parent/"validation_candidates.csv"
        if digest(val)!=cfg["validation_sha256"]:
            raise ValueError("Future information could have changed the validation selection")
        weight=pd.read_csv(val).sort_values(by=["rmse_accuracy","weight"],ascending=[False,True],kind="stable").iloc[0]["weight"]
        if weight!=cfg["sydney_weight"]:
            raise ValueError("Freeze does not reproduce the validation-only blend choice")
        rows[key]=cfg
    return rows


def summarize(table):
    draws=np.random.default_rng(114).integers(0,15,(10_000,5,1))+np.arange(3)
    draws=(draws%15).reshape(10_000,15)
    all_results=[]
    for (branch,clock,product,scope),frame in table.groupby(["branch","clock","product","scope"],sort=False):
        monthly=frame.groupby(["task","zone"])[list(MODELS)].mean().groupby("task").mean()
        scores={key:float(monthly[key].mean()) for key in MODELS}
        row={"branch":branch,"clock":clock,"product":product,"scope":scope,"months":len(monthly),"observed":int(frame.points.sum()),
             "score":scores,"months_at_95":int(monthly.sydney_frozen.ge(95).sum()),"paired":{}}
        for a,b in DELTA:
            delta=monthly[a]-monthly[b]
            intervals=None
            if len(delta)>=6:
                subset=delta.reindex(range(1,16)).to_numpy()[draws]
                have=subset[np.isfinite(subset).any(axis=1)]
                intervals=np.quantile(np.nanmean(have,axis=1),[.025,.975]).tolist()
            row["paired"][a+"_minus_"+b]={"delta_pp":float(delta.mean()),"month_wins":int(delta.gt(0).sum()),
                                         "95pct_contiguous_month_block":intervals}
        all_results.append(row)
    return all_results


def main(a):
    if (a.root/"run.exit").read_text().strip()!="0":
        raise ValueError("Requires terminal Sydney outcome")
    a.out.mkdir(parents=True,exist_ok=True)
    root=a.root/"run"
    cfg=get(a.root/"registration.json")
    configs=fit_receipts(root,a.prior)
    if any(row["sydney_weight"]>0 and (row["validation_gate_rows"]<cfg["validation_min_gated_scored_points"]
            or row["validation_gate_utc_dates"]<cfg["validation_min_gated_target_utc_dates"]) for row in configs.values()):
        raise ValueError("Low-support validation expected the sealed zero Sydney weight")
    canberra=archived_weather(a.canberra,"canberra_taf.npz")
    sydney=archived_weather(a.sydney,"sydney_taf.npz")
    base_sel,new_sel=digest(a.prior/"selection.json"),digest(root/"selection.json")
    work=[]
    for branch in STAGES:
        for clock,product in CASES:
            for task in range(1,16):
                key=f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"
                work.append((root,a.prior,canberra,sydney,cfg,branch,clock,task,product,configs[key],base_sel,new_sel))
    cases={}
    records=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for key,proof,rows in pool.map(paired_case,work):
            cases[key]=proof
            records.extend(rows)
            if len(cases)%15==0:
                print(key,len(cases),flush=True)
    table=pd.DataFrame(records)
    table_path=a.out/"sydney_paired_station_months.csv"
    table.to_csv(table_path,index=False,float_format="%.8f")
    summaries=summarize(table)
    observed=[]
    for row in summaries:
        if row["branch"]=="original_test" or row["scope"]!="official_all":
            continue
        official=get(a.root/(row["branch"]+".json"))
        actual=next(v for v in official if (v["clock"],v["product"])==(row["clock"],row["product"]))
        assert abs(actual["average_rmse_accuracy"]["validation_frozen"]-row["score"]["sydney_frozen"])<1e-6
        observed.append(row)
    registrations=Counter()
    for key,section in configs.items():
        if section["sydney_weight"]>0:
            registrations[(key.split("/")[0]+"/"+key.split("/")[2])]+=1
    report={"previous_canberra_selection_sha256":base_sel,"sydney_selection_sha256":new_sel,"registration_sha256":digest(a.root/"registration.json"),
            "same_spec_control_model_sha256_exact":len(configs),"checked_cases":len(cases),"nonzero_weights":dict(registrations),
            "paired_station_month_csv_sha256":digest(table_path),"all_new_predictions_exact_off_gate":True,"cases":cases,"scores":summaries}
    (a.out/"sydney_paired.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(observed,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","prior","canberra","sydney","out"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())

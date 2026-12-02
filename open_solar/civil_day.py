"""Replay the frozen GEFCom D+1 model at midnight under an eastern Australian civil clock."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import radar,radar_area,radar_model
from .airport import AirportReports
from .cfs_model import RegionalForecast
from .cloud_motion import CloudArchive,SatelliteInputs
from .contest_replay import contest_sites,read_intervals
from .data import load_sites
from .jma_inputs import JapanForecast
from .panel_model import load_spec
from .radar_area import AreaArchive
from .radar_model import RadarInputs,preceding
from .run import combine,file_hash,fingerprint,model_prediction,save_json,save_predictions
from .satellite_model import paired,predecessors

TZ="Australia/Sydney"


def verify(folder,truth,freeze,registration):
    data=pd.read_csv(folder/"test_predictions.csv.gz",low_memory=False)
    stamp=lambda k:pd.to_datetime(data[k],format="mixed",utc=True)
    ix,target,end=(stamp(k) for k in ("issue_utc","target_start_utc","target_end_utc"))
    local=target.dt.tz_convert(TZ)
    starts=local[data.step.eq(1)]
    expected=ix+pd.to_timedelta(data.step,unit="h")
    if (data.duplicated(["zone","issue_utc","step"]).any() or not data.groupby(["zone","issue_utc"]).size().eq(72).all()
            or not data.scored.equals(data.step<=24) or not target.equals(expected) or not end.equals(target+pd.Timedelta(hours=1))
            or starts.dt.hour.ne(0).any() or starts.dt.minute.ne(0).any() or not np.isfinite(data.prediction).all()
            or not data.capacity.eq(1.).all()):
        raise ValueError("Civil date, product horizon, or issued forecast is invalid")
    for key,minutes in (("history_end_utc",0),("weather_cycle_utc",0),("airport_observation_utc",60),
                        ("cfs_cycle_utc",360),("jma_cycle_utc",360),("jma_file_available_utc",0),
                        ("ir_scan_utc",90),("radar_last_source_end_utc",30)):
        v=stamp(key)
        if (v+pd.Timedelta(minutes=minutes)>ix).any(): raise ValueError(f"Late civil-time input {key}")
    source=read_intervals(truth,["POWER"]).POWER
    index=pd.MultiIndex.from_arrays([data.zone,target],names=["ZONEID","time"])
    observed=source.reindex(index).to_numpy()
    np.testing.assert_allclose(observed,data.observed,rtol=0,atol=1e-7,equal_nan=True)
    rows=data[data.scored].copy()
    mask=data.scored & data.observed.notna()
    rows["month"]=local[data.scored].dt.strftime("%Y-%m")
    err=rows.prediction-rows.observed
    rows["abs"],rows["sq"]=err.abs(),err**2
    monthly=rows.groupby(["zone","month"]).agg(expected=("step","size"),observed=("observed","count"),
                mae=("abs","mean"),mse=("sq","mean")).reset_index()
    monthly["mae_accuracy"]=100*(1-monthly.mae)
    monthly["rmse_accuracy"]=100*(1-np.sqrt(monthly.mse))
    monthly.to_csv(folder/"audit_monthly.csv",index=False)
    scores=monthly.groupby("zone")[["mae_accuracy","rmse_accuracy"]].mean().mean().to_dict()
    save_json(folder/"test.json",{**scores,"selection_sha256":freeze,"registration_sha256":registration})
    save_json(folder/"audit.json",{**scores,"expected_scoring_points":len(rows),"observed_scoring_points":int(mask.sum()),
        "output_steps_per_issue":72,"station_issues":int(data.groupby(["zone","issue_utc"]).ngroups),
        "raw_truth_verified":True,"availability_verified_under_configured_lags":True})
    save_json(folder/"civil_audit.json",{"timezone":TZ,"first_day_hours":24,"actual_original_utc_reproduced":True,
        "scored_observed":int(mask.sum()),"with_target_jma":int((mask&data.jma_target_weather_present).sum()),
        "with_cfs":int((mask&stamp("cfs_cycle_utc").notna()).sum()),"with_radar":int((mask&stamp("radar_current_scan_end_utc").notna()).sum()),
        "truth_sha256":file_hash(truth),"code_sha256":file_hash(Path(__file__))})
    return scores


def task_run(job):
    a,task=job
    group=f"gefcom_task_{task:02d}"
    rel=Path(group)/"d1"
    a.dataset="gefcom"
    seals=[json.loads((p/"selection.json").read_text()) for p in (a.prior_jma,a.panel,a.cfs)]
    specs,upstream=predecessors(a,group,"d1",seals,fingerprint(a,task))
    satellite=load_spec(a.previous_sat/rel,"models")
    selected=load_spec(a.area/rel,"models")
    key=str(rel/"frozen.json")
    for directory in (a.previous_sat,a.area):
        matrix=json.loads((directory/"selection.json").read_text())
        if len(matrix)!=45 or matrix[key]!=file_hash(directory/key):
            raise ValueError("Incomplete or changed upstream selection")
    for path,cfg in ((a.previous_sat/rel,satellite),(a.area/rel,selected)):
        if file_hash(path/"validation_candidates.csv")!=cfg["validation_sha256"]:
            raise ValueError("Previous validation evidence changed")
    signed=selected["inputs"]
    expected={**upstream,**satellite["inputs"],"previous_satellite":file_hash(a.previous_sat/key),
        "satellite_seal":file_hash(a.previous_sat/"selection.json"),"radar_sha256":file_hash(a.echo),
        "source.json":file_hash(a.provenance),"radar_registration":file_hash(a.area_registration),
        **{p.name:file_hash(p) for p in (a.motion,a.raw_images,Path(radar.__file__),Path(radar_area.__file__),Path(radar_model.__file__))}}
    if any(signed.get(k)!=v for k,v in expected.items()):
        raise ValueError("Source data or fitted chain changed")
    region,air,jp=RegionalForecast(a.archive),AirportReports(a.airport),JapanForecast(a.jma)
    ir,areas=CloudArchive(a.motion),AreaArchive(a.echo)
    with threadpool_limits(limits=a.threads):
        for official in (False,True):
            branch=Path("official_rolling") if official else Path()
            if official: sites,truth,_=contest_sites(a.data,task)
            else:
                sites=load_sites(a.data,"gefcom",task)
                truth=a.data/f"gefcom2014_solar/Solar/Task {task}/train{task}.csv"
            sources=[RadarInputs(SatelliteInputs(s,sites,region,cf,air,jp,j,ir,loc,90),areas,30) for s,cf,j,loc in
                     zip(sites,specs[2]["grid_indices"],specs[0]["cells"],satellite["cells"])]
            for zone in ("UTC",TZ):
                if zone!= "UTC":
                    for src in sources:
                        item=src.base.s
                        # Preserve every feature calibration and its UTC training clock. Only the evaluation calendar moves.
                        src.base.s=replace(item,time=item.time.tz_convert(zone))
                meta,x,refs=combine(sources,"d1","test","export")
                refs["previous_satellite"]=preceding(a,group,"d1",x,refs,specs,satellite)
                y=np.zeros(len(meta))
                for k,w in selected["weights"].items():
                    p=refs[k] if k in refs else model_prediction(joblib.load(a.area/rel/(k+".joblib")),x,refs)
                    y+=w*np.asarray(p)
                if zone=="UTC":
                    paired(a.area/branch/rel/"test_predictions.csv.gz",meta,y,sites[0].capacity)
                    continue
                folder=a.output/branch/rel
                folder.mkdir(parents=True,exist_ok=True)
                save_predictions(folder/"test_predictions.csv.gz",meta,y,sites[0],"d1")
                result=verify(folder,truth,file_hash(a.area/"selection.json"),file_hash(a.registration))
                print(task,branch,zone,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","archive","airport","regional","cfs","panel","panel-registration","prior-jma","jma-registration","jma",
              "motion","raw-images","previous-sat","area","area-registration","echo","provenance","registration","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=5)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(task_run,[(a,task) for task in range(1,16)]))

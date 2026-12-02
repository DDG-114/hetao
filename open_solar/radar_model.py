"""Forecast solar power using single-scan radar echoes available before the issue."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import cloud_motion, radar, radar_area, satellite, satellite_model
from .airport import AirportReports
from .audit import audit
from .cfs_model import RegionalForecast
from .cloud_motion import CloudArchive, SatelliteInputs
from .contest_replay import contest_sites
from .data import load_sites
from .features import product
from .jma_inputs import JapanForecast
from .panel_model import PRODUCTS, load_spec, verify_observation_times
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions
from .satellite_model import old_forecast, paired, predecessors


class RadarArchive:
    def __init__(self,path):
        with np.load(path) as a:
            self.stop,self.echo = a["stop"],a["echo"]
            if tuple(a["names"])!=radar.FIELDS or self.echo.shape!=(len(self.stop),len(radar.FIELDS)):
                raise ValueError("Radar product axes differ from the registered geometry")
        if not np.all(np.diff(self.stop)>0):
            raise ValueError("Unordered radar sample")

    def gather(self,issue,delay,back):
        cutoff = issue-(delay+back)*60
        row = np.searchsorted(self.stop,cutoff,side="right")-1
        safe = np.maximum(row,0)
        ok = (row>=0)&(cutoff-self.stop[safe]<=90*60)
        return np.where(ok[:,None],self.echo[safe],np.nan),np.where(ok,self.stop[safe],-1)

    def features(self,issue,delay):
        unique,take = np.unique(issue,return_inverse=True)
        now,current = self.gather(unique,delay,0)
        latest = current.copy()
        features = {"radar_"+k:np.log1p(35*now[:,j]) for j,k in enumerate(radar.FIELDS)}
        for lag in (60,180):
            previous,stop = self.gather(unique,delay,lag)
            latest = np.maximum(latest,stop)
            for k in ("inner_15_all","outer_15_all","inner_35_all","outer_35_all"):
                j = radar.FIELDS.index(k)
                features[f"radar_change_{lag}_{k}"] = np.log1p(35*now[:,j])-np.log1p(35*previous[:,j])
        features["radar_shading_proxy"] = .08*features["radar_inner_15_all"]+.04*features["radar_outer_15_all"]
        features["radar_age_hours"] = np.where(current>=0,(unique-current)/3600.,np.nan)
        if np.any((latest>=0)&(latest+delay*60>unique)):
            raise ValueError("A future radar sweep entered a forecast")
        return pd.DataFrame({k:v[take] for k,v in features.items()},dtype=np.float32),latest[take],current[take]


class RadarInputs:
    def __init__(self,base,echo,delay):
        self.base,self.echo,self.delay = base,echo,delay

    def build(self,name,split,mode):
        meta,x,refs = self.base.build(name,split,mode)
        frame,latest,current = self.echo.features(meta.issue_utc.to_numpy(),self.delay)
        lead = (meta.target_start_utc.to_numpy()-meta.issue_utc.to_numpy())/3600.+.5
        shade = np.clip(np.nan_to_num(frame.radar_shading_proxy.to_numpy()),0.,.35)*np.exp(-lead/5.)
        adjusted = refs.ir_cloud.to_numpy()*(1.-shade)
        refs["echo_cloud"] = adjusted
        frame["radar_projection"] = adjusted
        frame["radar_sun_interaction"] = shade*x.sun_up.to_numpy()
        meta["radar_last_source_end_utc"] = pd.to_datetime(latest,unit="s",utc=True).where(latest>=0)
        meta["radar_current_scan_end_utc"] = pd.to_datetime(current,unit="s",utc=True).where(current>=0)
        return meta,pd.concat([x,frame],axis=1),refs


def preceding(args,group,name,x,refs,specs,config):
    refs["previous_jma"] = old_forecast(args,group,name,x,refs,specs)
    y = np.zeros(len(x))
    for key,w in config["weights"].items():
        part = refs[key] if key in refs else model_prediction(joblib.load(args.previous_sat/group/name/(key+".joblib")),x,refs)
        y += w*np.asarray(part)
    return y


def fit(folder,name,inputs,previous,signed,threads):
    meta,x,refs = combine(inputs,name,"train","train")
    vm,vx,vrefs = combine(inputs,name,"val","score")
    refs["previous_satellite"] = previous(x,refs)
    vrefs["previous_satellite"] = previous(vx,vrefs)
    pred = vrefs[["previous_satellite","echo_cloud"]].copy()
    first,last = product(inputs[0].base.s,name)[1:]
    w = np.where((meta.step>first)&(meta.step<=last),1.,.18)
    weights = {}
    radar_cols = [c for c in x if c.startswith(("radar_","ir_","jma_mean_")) or c in
                  ("clear","lead_hours","zone","sun_up","p_lag0","recent","wx_cfs_ratio","sun_east","sun_north")]
    for key,cols,ref,learner in (
            ("radar_residual",radar_cols,"previous_satellite",HistGradientBoostingRegressor(max_iter=170,
                max_leaf_nodes=12,min_samples_leaf=55,learning_rate=.04,l2_regularization=8.,max_bins=127,
                early_stopping=False,random_state=114)),
            ("radar_complete",list(x.columns),"echo_cloud",CatBoostRegressor(iterations=420,depth=7,
                learning_rate=.055,l2_leaf_reg=8.,random_seed=114,thread_count=threads,
                allow_writing_files=False,verbose=False))):
        learner.fit(x[cols],meta.truth.to_numpy()-refs[ref].to_numpy(),sample_weight=w)
        weights[key] = {"regressor":learner,"columns":cols,"reference":ref}
        pred[key] = model_prediction(weights[key],vx,vrefs)
    ranked = choose(pred,Scoring(vm),name)
    chosen,hashes = ranked[0],{}
    for key in chosen["weights"]:
        if key in weights:
            f=folder/(key+".joblib")
            joblib.dump(weights[key],f,compress=2)
            hashes[f.name]=file_hash(f)
    table=folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in ranked]).to_csv(table,index=False)
    save_json(folder/"frozen.json",{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table)})
    print(folder.parent.name,name,"validation",chosen["candidate"],flush=True)


def verify(dest,delay):
    df=pd.read_csv(dest/"test_predictions.csv.gz")
    read=lambda k:pd.to_datetime(df[k],utc=True,format="mixed")
    ix,latest,current=(read(k) for k in ("issue_utc","radar_last_source_end_utc","radar_current_scan_end_utc"))
    age=(ix-latest).dt.total_seconds()/60.
    if ((age<delay).any() or (current>latest).any() or ((ix-current).dt.total_seconds()/60.>delay+90).any()
            or (read("ir_scan_utc")+pd.Timedelta(minutes=90)>ix).any() or (read("jma_file_available_utc")>ix).any()):
        raise ValueError("Radar, satellite or numerical forecast used before simulated arrival")
    measured=df.scored & df.observed.notna()
    save_json(dest/"radar_audit.json",{"previous_reproduced":True,"delay_minutes":delay,
        "minimum_radar_age_minutes":float(age.min()) if age.notna().any() else None,
        "scoring_points":int(measured.sum()),"scored_with_recent_scan":int((measured&current.notna()).sum())})


def run_task(job):
    a,task=job
    a.dataset="gefcom"
    official=a.phase=="official"
    truth=None
    if official:
        sites,truth,clock=contest_sites(a.data,task)
    else:
        sites=load_sites(a.data,"gefcom",task)
    seals=[json.loads((p/"selection.json").read_text()) for p in (a.prior_jma,a.panel,a.cfs)]
    sat_seal=json.loads((a.previous_sat/"selection.json").read_text())
    if any(len(v)!=45 for v in [*seals,sat_seal]):
        raise ValueError("Previous model matrix incomplete")
    raw=file_hash(a.raw_images)
    with np.load(a.motion) as m:
        if m["source_sha256"].item()!=raw:
            raise ValueError("Satellite motion and source image differ")
    radar_sha=file_hash(a.echo)
    if radar_sha!=json.loads(a.provenance.read_text())["processed_sha256"]:
        raise ValueError("Radar data and source inventory differ")
    shared={p.name:file_hash(p) for p in (a.motion,Path(satellite.__file__),Path(cloud_motion.__file__),Path(satellite_model.__file__))}
    shared.update({a.raw_images.name:raw,"satellite_registration":file_hash(a.sat_registration),
                   "jma_selection":file_hash(a.prior_jma/"selection.json")})
    added={p.name:file_hash(p) for p in (a.provenance,Path(radar.__file__),Path(radar_area.__file__),Path(__file__))}
    added.update(radar_sha256=radar_sha,radar_registration=file_hash(a.registration),satellite_seal=file_hash(a.previous_sat/"selection.json"))
    matrices=None if a.phase=="fit" else json.loads((a.output/"selection.json").read_text())
    radar_field=radar_area.AreaArchive(a.echo) if a.source_kind=="area" else RadarArchive(a.echo)
    images=CloudArchive(a.motion)
    region,air,japan=RegionalForecast(a.archive),AirportReports(a.airport),JapanForecast(a.jma)
    group=f"gefcom_task_{task:02d}"
    basic=fingerprint(a,task)
    delay=60 if a.phase=="delay" else 30
    with threadpool_limits(limits=a.threads):
        for name in PRODUCTS:
            specs,prior=predecessors(a,group,name,seals,basic)
            rel=f"{group}/{name}/frozen.json"
            sat=load_spec(a.previous_sat/group/name,"models")
            if (sat["inputs"]!={**prior,**shared} or file_hash(a.previous_sat/rel)!=sat_seal[rel] or
                sat["validation_sha256"]!=file_hash(a.previous_sat/group/name/"validation_candidates.csv")):
                raise ValueError("Previous satellite chain differs")
            signed={**sat["inputs"],**added,"previous_satellite":sat_seal[rel]}
            folder=a.output/group/name
            folder.mkdir(parents=True,exist_ok=True)
            freeze=folder/"frozen.json"
            if freeze.exists():
                cfg=load_spec(folder,"models")
                if cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(folder/"validation_candidates.csv"):
                    raise ValueError("Frozen radar training or validation changed")
                if a.phase=="fit": continue
            inputs=[RadarInputs(SatelliteInputs(s,sites,region,cf,air,japan,jp,images,ir,90),radar_field,delay)
                    for s,cf,jp,ir in zip(sites,specs[2]["grid_indices"],specs[0]["cells"],sat["cells"])]
            def previous(x,refs):
                return preceding(a,group,name,x,refs,specs,sat)
            if a.phase=="fit":
                fit(folder,name,inputs,previous,signed,a.threads)
                continue
            if len(matrices)!=45 or matrices[rel]!=file_hash(freeze):
                raise ValueError("All radar choices must precede replay")
            meta,x,refs=combine(inputs,name,"test","export")
            refs["previous_satellite"]=previous(x,refs)
            old_root=a.previous_sat/("official_rolling" if official else "")
            paired(old_root/group/name/"test_predictions.csv.gz",meta,refs.previous_satellite.to_numpy(),sites[0].capacity)
            y=np.zeros(len(meta))
            for key,w in cfg["weights"].items():
                component=refs[key] if key in refs else model_prediction(joblib.load(folder/(key+".joblib")),x,refs)
                y+=w*np.asarray(component)
            branch={"official":"official_rolling","test":"","delay":"delay60"}[a.phase]
            dest=a.output/branch/group/name
            dest.mkdir(parents=True,exist_ok=True)
            save_predictions(dest/"test_predictions.csv.gz",meta,y,sites[0],name)
            first,last=product(sites[0],name)[1:]
            mask=(meta.step>first)&(meta.step<=last)
            extra={"solution_sha256":file_hash(truth),"clock_sha256":file_hash(clock)} if official else {}
            save_json(dest/"test.json",{**Scoring(meta[mask]).metrics(y[mask]),"selection_sha256":file_hash(a.output/"selection.json"),**extra})
            verify_observation_times(dest,60)
            verify(dest,delay)
            checked=audit(a.output/branch,a.data,"gefcom",task,name,truth_csv=truth)
            print(task,name,a.phase,checked["rmse_accuracy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","airport","regional","cfs","panel","panel-registration","prior-jma","jma-registration","jma",
                "motion","raw-images","previous-sat","sat-registration","echo","provenance","registration","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","test","official","delay"),required=True)
    p.add_argument("--source-kind",choices=("polar","area"),default="polar")
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.phase=="seal":
        matrix={f"gefcom_task_{t:02d}/{n}/frozen.json":file_hash(a.output/f"gefcom_task_{t:02d}"/n/"frozen.json")
                for t in range(1,16) for n in PRODUCTS}
        save_json(a.output/"selection.json",matrix)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(run_task,[(a,t) for t in a.tasks]))

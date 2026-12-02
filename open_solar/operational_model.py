"""Test four as-issued weather cycles across all contest horizons and both day-ahead clocks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import civil_day, civil_weather_model, jma_cycles, radar, radar_area, radar_model, sixhour_weather
from .airport import AirportReports
from .audit import audit
from .cfs_model import RegionalForecast
from .cloud_motion import CloudArchive, SatelliteInputs
from .contest_replay import contest_sites
from .data import load_sites
from .features import product, windows
from .jma_inputs import JapanForecast, cloud_transmission
from .panel_model import load_spec, verify_observation_times
from .radar_model import RadarInputs, preceding
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions
from .satellite_model import paired, predecessors

CASES = (("utc","near"),("utc","4h"),("utc","d1"),("local","d1"))


class OperationalInputs:
    def __init__(self,prior,forecast,cells):
        self.prior,self.forecast,self.cells = prior,forecast,np.asarray(cells)

    def build(self,name,split,mode):
        meta,x,refs = self.prior.build(name,split,mode)
        base = self.prior.area.base
        issue,target,_ = windows(base.s,name,split,mode)
        now,start = base.unix[issue],base.unix[target]+base.s.step//2
        wx,cycle,stamp = self.forecast.lookup(now,start,self.cells)
        other,past,arrived = self.forecast.lookup(now-21600,start,self.cells)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            trans = cloud_transmission(wx)
            avg,spread = np.nanmean(trans,axis=1),np.nanstd(trans,axis=1)
            before = np.nanmean(cloud_transmission(other),axis=1)
            mean = np.nanmean(wx,axis=1)
        clear = base.clear_panel[target]
        physical = np.clip(np.where(np.isfinite(avg),clear*avg,refs.ir_cloud),-.02,1.1)
        added = {f"six_{k}":mean[:,j] for j,k in enumerate(jma_cycles.NAMES)}
        added.update(six_transmission=avg,six_cloud_spread=spread,six_change=avg-before,
                     six_output_revision=clear*(avg-before),six_older_transmission=before,six_projection=physical,
                     six_cycle_age=np.where(cycle>=0,(now-cycle)/3600.,np.nan),
                     six_cycle_hour=np.where(cycle>=0,cycle//3600%24,np.nan))
        for col,array in (("six_cycle_utc",cycle),("six_file_utc",stamp),("six_prior_cycle_utc",past),("six_prior_file_utc",arrived)):
            meta[col]=pd.to_datetime(array,unit="s",utc=True).where(array>=0)
        refs["operational_physics"] = physical
        return meta,pd.concat([x,pd.DataFrame(added,index=x.index,dtype=np.float32)],axis=1),refs


def fit(folder,sources,name,prior,signed,threads):
    tr,x,refs = combine(sources,name,"train","train")
    va,vx,vr = combine(sources,name,"val","score")
    refs["incumbent"] = prior(x,refs)
    vr["incumbent"] = prior(vx,vr)
    pred = vr[["incumbent","operational_physics"]].copy()
    _,first,stop = product(sources[0].prior.area.base.s,name)
    weight = np.where((tr.step>first)&(tr.step<=stop),1.,.18)
    core = [col for col in x if col.startswith(("six_","ir_","extended_")) or col in
            ("zone","lead_hours","clear","sun_up","sun_east","sun_north","p_lag0","recent","wx_transmission")]
    candidates = (
        ("cycle_revision",core,"incumbent",HistGradientBoostingRegressor(max_iter=180,
            max_leaf_nodes=14,min_samples_leaf=50,learning_rate=.045,l2_regularization=8.,
            max_bins=127,early_stopping=False,random_state=114)),
        ("cycle_weather",list(x),"operational_physics",CatBoostRegressor(iterations=430,depth=7,
            learning_rate=.055,l2_leaf_reg=9.,random_seed=114,thread_count=threads,
            allow_writing_files=False,verbose=False)))
    models={}
    for key,cols,ref,model in candidates:
        model.fit(x[cols],tr.truth.to_numpy()-refs[ref].to_numpy(),sample_weight=weight)
        models[key]={"regressor":model,"columns":cols,"reference":ref}
        pred[key]=model_prediction(models[key],vx,vr)
    ranked = choose(pred,Scoring(va),name)
    chosen,hashes = ranked[0],{}
    for key in chosen["weights"]:
        if key in models:
            path=folder/(key+".joblib")
            joblib.dump(models[key],path,compress=2)
            hashes[path.name]=file_hash(path)
    table=folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in ranked]).to_csv(table,index=False)
    save_json(folder/"frozen.json",{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table)})
    print(folder,name,chosen["candidate"],flush=True)


def spec_check(root,key,count):
    matrix=json.loads((root/"selection.json").read_text())
    folder=root/Path(key).parent
    cfg=load_spec(folder,"models")
    if (len(matrix)!=count or matrix[key]!=file_hash(root/key)
            or cfg["validation_sha256"]!=file_hash(folder/"validation_candidates.csv")):
        raise ValueError("Previous weights or validation changed")
    return cfg


def check_times(dest,old):
    df=pd.read_csv(dest/"test_predictions.csv.gz",low_memory=False)
    read=lambda k:pd.to_datetime(df[k],utc=True,format="mixed")
    origin=read("issue_utc")
    for hours,ck,fk in ((0,"six_cycle_utc","six_file_utc"),(6,"six_prior_cycle_utc","six_prior_file_utc"),
                        (0,"extended_cycle_utc","extended_latest_file_utc"),(0,"extended_change_cycle_utc","extended_change_file_utc")):
        cycle,arrived=read(ck),read(fk)
        deadline=origin-pd.Timedelta(hours=hours)
        if (not cycle.isna().equals(arrived.isna()) or (arrived<cycle).any() or
                (cycle+pd.Timedelta(hours=6)>deadline).any() or (arrived>deadline).any()):
            raise ValueError("A forecast or its previous version was used before release")
    selected=(df.scored & df.observed.notna())
    cycle=read("six_cycle_utc")
    older=read("six_prior_cycle_utc")
    save_json(dest/"operational_audit.json",{"previous_sha256":file_hash(old),"minimum_release_buffer_hours":6,
        "scoring_points":int(selected.sum()),"covered":int((selected&cycle.notna()).sum()),
        "with_two_different_cycles":int((selected&cycle.notna()&older.notna()&cycle.ne(older)).sum()),
        "by_cycle_utc":{str(h):int((selected&cycle.dt.hour.eq(h)).sum()) for h in (0,6,12,18)}})


def run_task(job):
    a,task=job
    group=f"gefcom_task_{task:02d}"
    a.dataset="gefcom"
    official=a.phase=="official"
    if official:sites,truth,clock=contest_sites(a.data,task)
    else:
        sites=load_sites(a.data,"gefcom",task)
        truth=a.data/f"gefcom2014_solar/Solar/Task {task}/train{task}.csv"
    hashes=[json.loads((p/"selection.json").read_text()) for p in (a.prior_jma,a.panel,a.cfs)]
    basic=fingerprint(a,task)
    h2,h4=file_hash(a.two_weather),file_hash(a.four_weather)
    source=json.loads(a.four_source.read_text())
    if (h2!=json.loads(a.two_source.read_text())["sha256"] or source["sha256"]!=h4 or
            source["previous_sha256"]!=h2 or source["code_sha256"]!=file_hash(Path(sixhour_weather.__file__))):
        raise ValueError("Operational forecasts differ from published archive manifest")
    signature={"four_cycles":h4,"two_cycles":h2,"four_source":file_hash(a.four_source),
        "two_source":file_hash(a.two_source),"registration":file_hash(a.registration),
        "area_seal":file_hash(a.area/"selection.json"),"two_fit_seal":file_hash(a.two_fit/"selection.json"),
        **{p.name:file_hash(p) for p in (Path(__file__),Path(civil_weather_model.__file__),Path(jma_cycles.__file__),
          Path(sixhour_weather.__file__),Path(civil_day.__file__),a.motion,a.raw_images)}}
    cf,air,jp=RegionalForecast(a.archive), AirportReports(a.airport), JapanForecast(a.jma)
    cloud,areas=CloudArchive(a.motion),radar_area.AreaArchive(a.echo)
    two,four=jma_cycles.CycleArchive(a.two_weather),sixhour_weather.Forecast(a.four_weather)
    with threadpool_limits(limits=a.threads):
        for zone,name in CASES:
            rel=Path(group)/name
            key=str(rel/"frozen.json")
            fullkey=str(Path(zone)/key)
            spec,signed=predecessors(a,group,name,hashes,basic)
            sat=spec_check(a.previous_sat,key,45)
            area=spec_check(a.area,key,45)
            prior_clock=spec_check(a.two_fit,key,15) if zone=="local" else None
            extra={"radar_sha256":file_hash(a.echo),"source.json":file_hash(a.area_source),
                   "radar_registration":file_hash(a.area_registration),"previous_satellite":file_hash(a.previous_sat/key),
                   "satellite_seal":file_hash(a.previous_sat/"selection.json"),**{p.name:file_hash(p) for p in
                   (a.motion,a.raw_images,Path(radar.__file__),Path(radar_area.__file__),Path(radar_model.__file__))}}
            if any(area["inputs"].get(k)!=v for k,v in {**signed,**sat["inputs"],**extra}.items()):
                raise ValueError("Upstream area or satellite sources have changed")
            if prior_clock is not None and (prior_clock["inputs"]["extended_jma"]!=h2 or
                    prior_clock["inputs"]["area_fit"]!=file_hash(a.area/key) or
                    prior_clock["inputs"]["weather_registration"]!=file_hash(a.two_registration) or
                    prior_clock["inputs"]["civil_weather_model.py"]!=signature["civil_weather_model.py"]):
                raise ValueError("Earlier local-clock model differs")
            signed={**area["inputs"],**signature,"clock":zone,"product":name,
                    "area_fit":file_hash(a.area/key),"two_fit":file_hash(a.two_fit/key) if zone=="local" else None}
            folder=a.output/zone/rel
            folder.mkdir(parents=True,exist_ok=True)
            freeze=folder/"frozen.json"
            cfg=None
            if freeze.exists():
                cfg=load_spec(folder,"models")
                if cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(folder/"validation_candidates.csv"):
                    raise ValueError("Frozen operational model or validation mismatch")
                if a.phase=="fit":continue
            if a.phase!="fit":
                seal=json.loads((a.output/"selection.json").read_text())
                if len(seal)!=60 or cfg is None or seal[fullkey]!=file_hash(freeze):
                    raise ValueError("Both clocks and all horizons must be sealed")
            inputs=[]
            for site,cfs_cells,jma_cells,ir_cells in zip(sites,spec[2]["grid_indices"],spec[0]["cells"],sat["cells"]):
                ir=SatelliteInputs(site,sites,cf,cfs_cells,air,jp,jma_cells,cloud,ir_cells,90)
                extended=civil_weather_model.CivilWeatherInputs(RadarInputs(ir,areas,30),two,jma_cells)
                if zone=="utc":extended.area.base.s=site
                inputs.append(OperationalInputs(extended,four,jma_cells))
            def previous(x,refs):
                refs["previous_satellite"]=preceding(a,group,name,x,refs,spec,sat)
                area_y=civil_weather_model.ensemble(a.area/rel,area,x,refs)
                if zone=="utc":return area_y
                refs["previous_civil"]=area_y
                return civil_weather_model.ensemble(a.two_fit/rel,prior_clock,x,refs)
            if a.phase=="fit":
                fit(folder,inputs,name,previous,signed,a.threads)
                continue
            branch="official_rolling" if official else ""
            meta,x,refs=combine(inputs,name,"test","export")
            refs["incumbent"]=previous(x,refs)
            old=(a.area if zone=="utc" else a.two_fit)/branch/rel/"test_predictions.csv.gz"
            paired(old,meta,refs.incumbent.to_numpy(),sites[0].capacity)
            y=civil_weather_model.ensemble(folder,cfg,x,refs)
            dest=a.output/zone/branch/rel
            dest.mkdir(parents=True,exist_ok=True)
            save_predictions(dest/"test_predictions.csv.gz",meta,y,sites[0],name)
            seal=file_hash(a.output/"selection.json")
            if zone=="local":
                metrics=civil_day.verify(dest,truth,seal,file_hash(a.registration))
            else:
                _,first,stop=product(sites[0],name)
                mask=(meta.step>first)&(meta.step<=stop)
                extra={"solution_sha256":file_hash(truth),"clock_sha256":file_hash(clock)} if official else {}
                save_json(dest/"test.json",{**Scoring(meta[mask]).metrics(y[mask]),"selection_sha256":seal,**extra})
                metrics=audit(a.output/zone/branch,a.data,"gefcom",task,name,truth_csv=truth)
            verify_observation_times(dest,60)
            radar_model.verify(dest,30)
            check_times(dest,old)
            print(task,zone,name,a.phase,metrics["rmse_accuracy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","airport","regional","cfs","panel","panel-registration","prior-jma","jma-registration",
                "jma","motion","raw-images","previous-sat","area","area-registration","echo","area-source","two-fit",
                "two-weather","two-source","two-registration","four-source","four-weather","registration","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","test","official"),required=True)
    p.add_argument("--jobs",type=int,default=5)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    args=p.parse_args()
    if args.phase=="seal":
        keys=[f"{z}/gefcom_task_{t:02d}/{name}/frozen.json" for t in range(1,16) for z,name in CASES]
        save_json(args.output/"selection.json",{k:file_hash(args.output/k) for k in keys})
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run_task,[(args,t) for t in args.tasks]))

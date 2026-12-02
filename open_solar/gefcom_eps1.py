"""Backtest JMA monthly or weekly ensembles against frozen GEFCom forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import gefcom_point_cfs as parent
from .gefcom_flux_inputs import FluxInputs, ShortwaveArchive, verify_flux
from . import jma_eps_inputs, jma_epsw_inputs

from open_solar import civil_day, civil_weather_model, jma_cycles, operational_model, radar_area, radar_model, sixhour_weather
from open_solar.airport import AirportReports
from open_solar.audit import audit
from open_solar.cfs_model import RegionalForecast
from open_solar.cloud_motion import CloudArchive, SatelliteInputs
from open_solar.features import product
from open_solar.jma_inputs import JapanForecast
from open_solar.panel_model import load_spec, verify_observation_times
from open_solar.radar_model import RadarInputs, preceding
from open_solar.run import Scoring, choose, combine, file_hash, model_prediction, save_json, save_predictions
from open_solar.satellite_model import paired


def fit(folder, sources, name, references, signature):
    train, x, r = combine(sources,name,"train","train")
    val, vx, vr = combine(sources,name,"val","score")
    base = sources[0].base
    deadline = base.unix[base.s.cuts[0]]
    valid = val.issue_utc.ge(deadline)
    if train.target_start_utc.max()+3600>deadline or not valid.any():
        raise ValueError("Overlap of train, validate, and issue ranges")
    references(x,r)
    references(vx,vr)
    weights = np.where(train.step.between(product(base.s,name)[1]+1,product(base.s,name)[2]),1.,.18)
    common = [col for col in x if col.startswith(("point_", "flux_", "ir_","six_")) or col in
              ("zone","clear","sun_up","sun_east","sun_north","clock_sin","clock_cos","lead_hours","p_lag0","recent")]
    eps = [col for col in x if col.startswith("eps_")]
    choices = vr[["incumbent_cfs"]].copy()
    models = {}
    for key, columns in (("comparable_without_eps",common),("eps_at_station",common+eps)):
        learner = HistGradientBoostingRegressor(max_iter=165,max_leaf_nodes=18,learning_rate=.052,
            min_samples_leaf=48,l2_regularization=8.,max_bins=127,early_stopping=False,random_state=114)
        learner.fit(x[columns],train.truth-r.incumbent_cfs,sample_weight=weights)
        models[key] = {"regressor":learner,"columns":columns,"reference":"incumbent_cfs"}
        choices[key] = model_prediction(models[key],vx,vr)
    ranked = choose(choices[valid],Scoring(val[valid]),name)
    chosen = ranked[0]
    model_hashes = {}
    for key, model in models.items():
        file = folder/(key+".joblib")
        joblib.dump(model,file,compress=2)
        model_hashes[file.name] = file_hash(file)
    table = folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in result.items() if k!="weights"} for result in ranked]).to_csv(table,index=False)
    save_json(folder/"frozen.json", {**chosen,"models":model_hashes,"inputs":signature,
        "train_until_utc":int(deadline),"validation_rows":int(valid.sum()),"validation_sha256":file_hash(table)})
    print(folder,chosen["candidate"],flush=True)


def predict(args, sites, sources, mode, rel, meter, task, zone, name, frozen, references, archive, latency, verify_ensemble):
    branch = {"test":"", "official":"official_rolling", "delay":"delay_sensitivity"}[mode]
    baseline_branch = "official_rolling" if mode!="test" else ""
    folder = args.output/zone/rel
    stage = args.output/zone/branch
    out = stage/rel
    out.mkdir(parents=True,exist_ok=True)
    meta, x, r = combine(sources,name,"test","export")
    references(x,r)
    new = civil_weather_model.ensemble(folder,frozen,x,r)
    for label, feature in (("proxy_prediction","comparable_without_eps"), ("point_prediction","eps_at_station")):
        meta[label] = model_prediction(joblib.load(folder/(feature+".joblib")),x,r)
    meta["operational_prediction"] = r.incumbent_cfs
    old = args.cfs_model/zone/baseline_branch/rel/"test_predictions.csv.gz"
    paired(old,meta,r.incumbent_cfs.to_numpy(),1.)
    save_predictions(out/"test_predictions.csv.gz",meta,new,sites[0],name)
    a,b = product(sites[0],name)[1:]
    selected = meta.step.between(a+1,b)
    scores = Scoring(meta[selected]).metrics(new[selected])
    lock,preset = file_hash(args.output/"selection.json"),file_hash(args.eps_registration)
    save_json(out/"test.json",{**scores,"selection_sha256":lock,"registration_sha256":preset})
    if zone=="local":
        verified = civil_day.verify(out,meter,lock,preset)
    else:
        verified = audit(stage,args.data,"gefcom",task,name,truth_csv=meter)
    verify_observation_times(out,60)
    radar_model.verify(out,30)
    operational_model.check_times(out,old)
    frame = pd.read_csv(out/"test_predictions.csv.gz",low_memory=False)
    issue = pd.to_datetime(frame.issue_utc,format="mixed",utc=True)
    known = verify_flux(frame,issue,args.delay_hours)
    verified_eps = verify_ensemble(frame,archive,latency)
    save_json(out/"eps_audit.json",{**known,**verified_eps,
        "frozen_cfs_baseline_exact_match":True,"cfs_baseline_sha256":file_hash(old)})
    print(task,zone,name,mode,verified["rmse_accuracy"],flush=True)


def task_run(job):
    args,task=job
    args.dataset="gefcom"
    args.coverage="calendar"
    co,air,jp=RegionalForecast(args.archive),AirportReports(args.airport),JapanForecast(args.jma)
    cloud,radar=CloudArchive(args.motion),radar_area.AreaArchive(args.echo)
    two,four=jma_cycles.CycleArchive(args.two_weather),sixhour_weather.Forecast(args.four_weather)
    with np.load(args.four_weather) as source:
        grid=source["lat"],source["lon"]
    flux=ShortwaveArchive(args.flux_dataset,args.flux_manifest)
    weekly = args.ensemble == "weekly"
    reader = jma_epsw_inputs if weekly else jma_eps_inputs
    ensemble = reader.EnsembleArchive(args.eps_dataset, args.eps_manifest)
    proof = json.loads(args.native_checks.read_text())
    if weekly:
        samples = proof["samples"]
        if ({item["native_members"] for item in samples} != {27, 51}
                or proof["verified_values"] < 3000 or any(item["maximum_abs_difference"] != 0 for item in samples)):
            raise ValueError("Missing independent native-field verification for JMA EPSW")
    else:
        reports = proof.get("reports", [proof])
        if (proof["tested_calendar_member_values"] < 10_000
                or any(set(report["fields"]) != {"rh850", "rh700", "precipitation"}
                       or not report["native_grib_end_time_matches"] for report in reports)):
            raise ValueError("Missing independent native-field verification for JMA EPS1")
    group=f"gefcom_task_{task:02d}"
    with threadpool_limits(limits=args.threads):
        for zone,name in parent.CASES:
            sites,meter,_,rel,_,spec,sat,rdr,local,ops=parent.grouped(args,task,zone,name,args.phase in ("official","delay"))
            point_folder=args.point_model/zone/rel
            point=operational_model.spec_check(args.point_model,f"{zone}/{rel}/frozen.json",45)
            cfs_folder=args.cfs_model/zone/rel
            cfs=operational_model.spec_check(args.cfs_model,f"{zone}/{rel}/frozen.json",45)
            if cfs["inputs"]["flux_archive"]!=flux.digest or cfs["inputs"]["point_freeze"]!=file_hash(point_folder/"frozen.json"):
                raise ValueError("The sealed CFS forecast and inputs no longer match")
            signed={**cfs["inputs"],"eps_data":ensemble.hash,"eps_manifest":file_hash(args.eps_manifest),
                "eps_native_checks":file_hash(args.native_checks),"eps_registration":file_hash(args.eps_registration),
                "eps_code":file_hash(Path(__file__)),"eps_inputs":file_hash(Path(reader.__file__)),
                "cfs_baseline":file_hash(cfs_folder/"frozen.json"),"eps_minimum_buffer_hours":args.eps_hours}
            latency = args.sensitivity_eps_hours if args.phase=="delay" else args.eps_hours
            sources=[]
            for site, cf, jma, ir in zip(sites,spec[2]["grid_indices"],spec[0]["cells"],sat["cells"]):
                image=SatelliteInputs(site,sites,co,cf,air,jp,jma,cloud,ir,90)
                area=civil_weather_model.CivilWeatherInputs(RadarInputs(image,radar,30),two,jma)
                if zone=="utc":
                    area.area.base.s=site
                issued=operational_model.OperationalInputs(area,four,jma)
                precise=parent.PointInputs(issued,four,grid,cloud)
                shortwave=FluxInputs(precise,flux,parent.LOCATION,args.delay_hours)
                sources.append(reader.EnsembleInputs(shortwave,ensemble,parent.LOCATION[site.zone],latency))

            def references(x, refs):
                refs["previous_satellite"]=preceding(args,group,name,x,refs,spec,sat)
                prior=civil_weather_model.ensemble(args.area/rel,rdr,x,refs)
                if local:
                    refs["previous_civil"]=prior
                    prior=civil_weather_model.ensemble(args.two_fit/rel,local,x,refs)
                refs["incumbent"]=prior
                refs["six_hour"]=civil_weather_model.ensemble(args.original/zone/rel,ops,x,refs)
                refs["exact_location"]=civil_weather_model.ensemble(point_folder,point,x,refs)
                refs["incumbent_cfs"]=civil_weather_model.ensemble(cfs_folder,cfs,x,refs)

            folder=args.output/zone/rel
            folder.mkdir(parents=True,exist_ok=True)
            freeze=folder/"frozen.json"
            if args.phase=="fit" and not freeze.exists():
                fit(folder,sources,name,references,signed)
                continue
            config=load_spec(folder,"models")
            if config["inputs"]!=signed or config["validation_sha256"]!=file_hash(folder/"validation_candidates.csv"):
                raise ValueError("The JMA EPS model and validation record differ")
            if args.phase=="fit":
                continue
            seal=json.loads((args.output/"selection.json").read_text())
            if len(seal)!=45 or seal[str(freeze.relative_to(args.output))]!=file_hash(freeze):
                raise ValueError("All validation models need to be fixed before the test")
            predict(args, sites, sources, args.phase, rel, meter, task, zone, name, config, references,
                    ensemble, latency, reader.verify_eps)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","airport","regional","cfs","panel","panel-registration","jma",
                "prior-jma","jma-registration","motion","raw-images","previous-sat","area","area-registration",
                "echo","area-source","two-fit","two-weather","two-source","two-registration","four-weather","four-source",
                "registration","ops-registration","original","point-model","flux-dataset","flux-manifest","cfs-model",
                "eps-dataset","eps-manifest","eps-registration","native-checks","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--ensemble", choices=("monthly", "weekly"), default="monthly")
    p.add_argument("--phase",choices=("fit","seal","test","official","delay"),required=True)
    p.add_argument("--delay-hours",type=int,default=12)
    p.add_argument("--eps-hours",type=int,default=6)
    p.add_argument("--sensitivity-eps-hours",type=int,default=24)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--jobs",type=int,default=7)
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    args=p.parse_args()
    if args.phase=="seal":
        files=[f"{zone}/gefcom_task_{task:02d}/{name}/frozen.json" for task in range(1,16) for zone,name in parent.CASES]
        save_json(args.output/"selection.json",{key:file_hash(args.output/key) for key in files})
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(task_run,[(args,task) for task in args.tasks]))

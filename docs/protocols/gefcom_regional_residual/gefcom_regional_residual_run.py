"""Backtest site-level MTSAT-2 imagery or interval-aligned fluxes for GEFCom."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import gefcom_point_cfs as parent
from .gefcom_flux_inputs import FluxInputs, ShortwaveArchive, verify_flux
from . import gefcom_ir4_inputs
from .gefcom_ir4_inputs import BandArchive, BandInputs
from . import gefcom_interval_inputs as interval
from . import gefcom_atmosphere_inputs as atmosphere
from . import gefcom_aus_taf_inputs as airport_taf
from . import regional_residual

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


def fit(folder, sources, name, references, signature, channel):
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
    band = [col for col in x if col.startswith("band_")]
    if channel in ("atmosphere", "taf"):
        common.extend(band)
        band = [col for col in x if col.startswith(channel+"_")]
    choices = vr[["incumbent_cfs"]].copy()
    models = {}
    for key, columns in ((f"comparable_without_{channel}",common),(f"{channel}_at_station",common+band)):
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


def predict(args, sites, sources, mode, rel, meter, task, zone, name, frozen, references, taf=None, regional=None, old_regional=None):
    branch = {"test":"", "official":"official_rolling", "delay":"delay_sensitivity"}[mode]
    baseline_branch = "official_rolling" if mode!="test" else ""
    folder = args.output/zone/rel
    stage = args.output/zone/branch
    out = stage/rel
    out.mkdir(parents=True,exist_ok=True)
    meta, x, r = combine(sources,name,"test","export")
    references(x,r)
    if regional:
        old_export=regional.root/zone/branch/rel/"test_predictions.csv.gz"
        new=regional.predict(folder,frozen,old_regional,old_export,meta,x,r,out)
    else:
        new = civil_weather_model.ensemble(folder,frozen,x,r)
        channel = ("taf" if taf else "atmosphere" if args.atmosphere_dataset
                   else "interval" if args.flux_interval else args.band.lower())
        for label, feature in (("proxy_prediction",f"comparable_without_{channel}"),
                               ("point_prediction",f"{channel}_at_station")):
            meta[label] = model_prediction(joblib.load(folder/(feature+".joblib")),x,r)
    meta["operational_prediction"] = r.incumbent_cfs
    old = args.cfs_model/zone/baseline_branch/rel/"test_predictions.csv.gz"
    paired(old,meta,r.incumbent_cfs.to_numpy(),1.)
    save_predictions(out/"test_predictions.csv.gz",meta,new,sites[0],name)
    a,b = product(sites[0],name)[1:]
    selected = meta.step.between(a+1,b)
    scores = Scoring(meta[selected]).metrics(new[selected])
    lock,preset = file_hash(args.output/"selection.json"),file_hash(args.band_registration)
    save_json(out/"test.json",{**scores,"selection_sha256":lock,"registration_sha256":preset})
    if zone=="local":
        verified = civil_day.verify(out,meter,lock,preset)
    else:
        verified = audit(stage,args.data,"gefcom",task,name,truth_csv=meter)
    verify_observation_times(out,60)
    radar_model.verify(out,30)
    operational_model.check_times(out,old)
    frame = pd.read_csv(out/"test_predictions.csv.gz",low_memory=False)
    clock = lambda key:pd.to_datetime(frame[key],format="mixed",utc=True)
    issue = clock("issue_utc")
    known = verify_flux(frame,issue,args.delay_hours)
    if args.flux_interval:
        hours = args.interval_delay_hours if mode == "delay" and not taf else args.delay_hours
        extra = interval.verify_intervals(frame, issue, hours)
        if args.atmosphere_dataset:
            extra.update(atmosphere.verify_atmosphere(frame, issue, hours))
        if taf:
            minutes = airport_taf.SENSITIVITY_DELAY if mode == "delay" else airport_taf.MAIN_DELAY
            extra.update(airport_taf.check_export(frame, issue, minutes, taf))
    else:
        last, prev = clock(f"{channel}_scene_utc"), clock(f"{channel}_previous_scene_utc")
        minutes = args.sensitivity_band_minutes if mode=="delay" else args.band_minutes
        if ((last+pd.Timedelta(minutes=minutes)>issue).any() or
            (prev+pd.Timedelta(minutes=minutes+60)>issue).any() or (prev>=last).any()):
            raise ValueError("The MTSAT scan was not available by forecast issue")
        retain = frame.scored & frame.observed.notna()
        extra = {f"{channel}_scored": int((retain&last.notna()).sum()),
                 f"{channel}_changes_scored": int((retain&prev.notna()).sum()),
                 f"{channel}_buffer_minutes": minutes,
                 "minimum_available_scan_age_minutes": float((issue-last).dt.total_seconds().min()/60.)}
    save_json(out/"band_audit.json", {
        **known, **extra, "paused_cfs_baseline_exact_match":True,"cfs_baseline_sha256":file_hash(old)})
    print(task,zone,name,mode,verified["rmse_accuracy"],flush=True)


def check_native_band(args, archive):
    proof = json.loads(args.native_checks.read_text())
    samples = proof["samples"]
    if args.band == "IR4":
        if (proof["band"] != "IR4" or len(samples) < 4
                or min(item["pearson"] for item in samples) < .96
                or max(item["mae_kelvin"] for item in samples) > 1.2):
            raise ValueError("Native sample imagery and quantitative IR4 scenes differ")
        return
    manifest = json.loads(args.band_manifest.read_text())
    if manifest["ir1_reference_sha256"] != file_hash(args.raw_images):
        raise ValueError("VIS reference clocks do not match the archived IR1 file")
    if proof["band"] != "VIS" or {item["stamp"][:4] for item in samples} != {"2012", "2013", "2014"}:
        raise ValueError("VIS requires independent native images from all three archive years")
    for item in samples:
        nominal = pd.to_datetime(item["stamp"], format="%Y%m%d%H%M", utc=True)
        stamp = int(nominal.timestamp())
        end = pd.Timestamp(item["observed_last_line_utc"])
        row = np.searchsorted(archive.epochs, stamp)
        if (row >= len(archive.epochs) or archive.epochs[row] != stamp
                or archive.digests[row] != item["display_sha256"]
                or sha256(archive.images[row].tobytes()).hexdigest() != item["crop_values_sha256"]
                or item["monotonic_spearman"] < .93 or item["valid_crop_cells"] < .95 * archive.images[row].size
                or not nominal < end <= nominal + pd.Timedelta(minutes=args.band_minutes)):
            raise ValueError("VIS image pixels or native scan timestamps could not be verified")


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
    taf = None
    regional = regional_residual.Experiment(args) if args.regional_residual_registration else None
    if args.flux_interval:
        interval.check_native_flux(args.native_checks, flux)
        channel, feature_archive, manifest, reader = "interval", flux.digest, args.flux_manifest, interval
        lag_signature = {"interval_main_delay_hours":args.delay_hours,
                         "interval_sensitivity_delay_hours":args.interval_delay_hours}
        proof_path = args.native_checks
        if args.atmosphere_dataset:
            thermal = atmosphere.AtmosphereArchive(args.atmosphere_dataset, args.atmosphere_manifest, flux)
            native = json.loads(args.atmosphere_checks.read_text())
            if native["compact_sha256"] != thermal.digest or native["compared_cells"] < 500 or native["max_abs_difference"] > .001:
                raise ValueError("Native longwave and water-vapour values do not match the reported audit")
            channel, feature_archive, manifest, reader = "atmosphere", thermal.digest, args.atmosphere_manifest, atmosphere
            proof_path = args.atmosphere_checks
            lag_signature["interval_clock_proof"] = file_hash(args.native_checks)
        if args.canberra_taf:
            taf = airport_taf.IssuedTAF(args.canberra_taf)
            channel, feature_archive, reader = "taf", taf.digest, airport_taf
            manifest = args.canberra_taf/"source.json"
            proof_path = args.canberra_taf/"taf_source_rows.jsonl"
            lag_signature.update(interval_clock_proof=file_hash(args.native_checks),
                                 taf_main_delay_minutes=airport_taf.MAIN_DELAY,
                                 taf_sensitivity_delay_minutes=airport_taf.SENSITIVITY_DELAY)
    else:
        band = BandArchive(args.band_dataset, args.band_manifest, cloud, args.band)
        check_native_band(args, band)
        channel, feature_archive, manifest, reader = args.band.lower(), band.hash, args.band_manifest, gefcom_ir4_inputs
        lag_signature = {f"{channel}_latency_minutes":args.band_minutes}
        proof_path = args.native_checks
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
            signed = {**cfs["inputs"], **lag_signature, f"{channel}_data":feature_archive,
                f"{channel}_manifest":file_hash(manifest),
                f"{channel}_native_checks":file_hash(proof_path), f"{channel}_registration":file_hash(args.band_registration),
                f"{channel}_code":file_hash(Path(__file__)), f"{channel}_inputs":file_hash(Path(reader.__file__)),
                "cfs_baseline":file_hash(cfs_folder/"frozen.json")}
            old_regional=regional.previous(zone,rel) if regional else None
            if old_regional:
                expected=old_regional[1]["inputs"]
                if any(expected[k]!=value for k,value in signed.items() if k not in {"taf_code","taf_registration"}):
                    raise ValueError("Matched Canberra source family differs from its sealed weather archives")
                signed.update(regional.signature,regional_paired_canberra_freeze=file_hash(old_regional[0]/"frozen.json"))
            sources=[]
            for site, cf, jma, ir in zip(sites,spec[2]["grid_indices"],spec[0]["cells"],sat["cells"]):
                image=SatelliteInputs(site,sites,co,cf,air,jp,jma,cloud,ir,90)
                area=civil_weather_model.CivilWeatherInputs(RadarInputs(image,radar,30),two,jma)
                if zone=="utc":
                    area.area.base.s=site
                issued=operational_model.OperationalInputs(area,four,jma)
                precise=parent.PointInputs(issued,four,grid,cloud)
                shortwave=FluxInputs(precise,flux,parent.LOCATION,args.delay_hours)
                if args.flux_interval:
                    hours = args.interval_delay_hours if args.phase == "delay" and not taf else args.delay_hours
                    fitted = interval.IntervalInputs(shortwave, hours)
                    if taf:
                        minutes = airport_taf.SENSITIVITY_DELAY if args.phase == "delay" else airport_taf.MAIN_DELAY
                        fitted = airport_taf.TAFInputs(fitted, taf, minutes)
                    elif args.atmosphere_dataset:
                        fitted = atmosphere.AtmosphereInputs(fitted, thermal, hours)
                    sources.append(fitted)
                else:
                    minutes = args.sensitivity_band_minutes if args.phase=="delay" else args.band_minutes
                    sources.append(BandInputs(shortwave,band,parent.LOCATION[site.zone],minutes))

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
                if regional:
                    regional.fit(folder,sources,name,references,signed,old_regional)
                else:
                    fit(folder,sources,name,references,signed,channel)
                continue
            config=load_spec(folder,"models")
            if config["inputs"]!=signed or config["validation_sha256"]!=file_hash(folder/"validation_candidates.csv"):
                raise ValueError("The MTSAT model and validation record differ")
            if args.phase=="fit":
                continue
            seal=json.loads((args.output/"selection.json").read_text())
            if len(seal)!=45 or seal[str(freeze.relative_to(args.output))]!=file_hash(freeze):
                raise ValueError("All validation models need to be fixed before the test")
            predict(args,sites,sources,args.phase,rel,meter,task,zone,name,config,references,taf,regional,old_regional)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","archive","airport","regional","cfs","panel","panel-registration","jma",
                "prior-jma","jma-registration","motion","raw-images","previous-sat","area","area-registration",
                "echo","area-source","two-fit","two-weather","two-source","two-registration","four-weather","four-source",
                "registration","ops-registration","original","point-model","flux-dataset","flux-manifest","cfs-model",
                "band-registration","native-checks","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--band-dataset",type=Path)
    p.add_argument("--band-manifest",type=Path)
    p.add_argument("--band", choices=("IR4", "VIS"), default="IR4")
    p.add_argument("--flux-interval",action="store_true")
    p.add_argument("--atmosphere-dataset",type=Path)
    p.add_argument("--atmosphere-manifest",type=Path)
    p.add_argument("--atmosphere-checks",type=Path)
    p.add_argument("--canberra-taf",type=Path)
    p.add_argument("--regional-residual-registration",type=Path)
    p.add_argument("--regional-residual-prior",type=Path)
    p.add_argument("--interval-delay-hours",type=int,default=30)
    p.add_argument("--phase",choices=("fit","seal","test","official","delay"),required=True)
    p.add_argument("--delay-hours",type=int,default=12)
    p.add_argument("--band-minutes",type=int,default=90)
    p.add_argument("--sensitivity-band-minutes",type=int,default=180)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--jobs",type=int,default=7)
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    args=p.parse_args()
    if args.regional_residual_registration and (not args.canberra_taf or not args.regional_residual_prior):
        p.error("Regional residual fit requires the matching Canberra TAF archive and predecessor")
    if not args.flux_interval and (args.band_dataset is None or args.band_manifest is None):
        p.error("Specify the archived MTSAT data and source manifest")
    if args.atmosphere_dataset and (not args.flux_interval or not args.atmosphere_manifest or not args.atmosphere_checks):
        p.error("Use --flux-interval and provide the native thermal manifest and checks")
    if args.canberra_taf and (not args.flux_interval or args.atmosphere_dataset):
        p.error("Use Canberra TAF with --flux-interval and a separate atmospheric experiment")
    if args.phase=="seal":
        files=[f"{zone}/gefcom_task_{task:02d}/{name}/frozen.json" for task in range(1,16) for zone,name in parent.CASES]
        save_json(args.output/"selection.json",{key:file_hash(args.output/key) for key in files})
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(task_run,[(args,task) for task in args.tasks]))

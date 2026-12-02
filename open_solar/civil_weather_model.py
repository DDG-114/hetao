"""Backtest as-issued, extended JMA forecasts at the previous evening's Australian civil-time issue."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import warnings

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import civil_day, jma_cycles, radar, radar_area, radar_model
from .airport import AirportReports
from .cfs_model import RegionalForecast
from .cloud_motion import CloudArchive, SatelliteInputs
from .contest_replay import contest_sites
from .data import load_sites
from .features import finite_or, windows
from .jma_inputs import JapanForecast, cloud_transmission
from .panel_model import load_spec
from .radar_model import RadarInputs, preceding
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions
from .satellite_model import paired, predecessors


class CivilWeatherInputs:
    def __init__(self, area_inputs, weather, cells):
        self.area = area_inputs
        self.weather = weather
        self.cells = np.asarray(cells)
        old = self.area.base.s
        self.area.base.s = replace(old, time=old.time.tz_convert(civil_day.TZ))

    def build(self, name, split, mode):
        meta, x, refs = self.area.build(name, split, mode)
        base = self.area.base
        issue, target, _ = windows(base.s, name, split, mode)
        origin = base.unix[issue]
        midpoint = base.unix[target] + base.s.step//2
        fields, cycle, arrived = self.weather.lookup(origin, midpoint, self.cells)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(fields, axis=1)
            transmission = cloud_transmission(fields)
            average = np.nanmean(transmission, axis=1)
            spread = np.nanstd(transmission, axis=1)
        measured = np.isfinite(average)
        adjusted = np.clip(finite_or(base.clear_panel[target]*average, refs.ir_cloud.to_numpy()), -.02, 1.1)
        new = {f"extended_{field}":mean[:,j] for j,field in enumerate(jma_cycles.NAMES)}
        new.update(extended_cloud_ratio=average, extended_spatial_spread=spread,
                   extended_physical=adjusted, extended_prior_difference=adjusted-refs.ir_cloud,
                   extended_age_hours=np.where(measured,(origin-cycle)/3600.,np.nan),
                   extended_cycle_hour=np.where(measured,cycle//3600%24,np.nan))
        earlier, change_cycle, change_file = self.weather.lookup(origin, midpoint-21600, self.cells)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            new["extended_six_hour_change"] = average-np.nanmean(cloud_transmission(earlier),axis=1)
        meta["extended_target_weather_present"] = measured
        meta["extended_cycle_utc"] = pd.to_datetime(cycle,unit="s",utc=True).where(cycle>=0)
        meta["extended_latest_file_utc"] = pd.to_datetime(arrived,unit="s",utc=True).where(arrived>=0)
        # Also audit the publication times used in the six-hour change.
        meta["extended_change_cycle_utc"] = pd.to_datetime(change_cycle,unit="s",utc=True).where(change_cycle>=0)
        meta["extended_change_file_utc"] = pd.to_datetime(change_file,unit="s",utc=True).where(change_file>=0)
        refs["extended_physics"] = adjusted
        return meta, pd.concat([x,pd.DataFrame(new,index=x.index,dtype=np.float32)],axis=1), refs


def ensemble(folder, spec, x, refs):
    total = np.zeros(len(x))
    for key, weight in spec["weights"].items():
        part = refs[key] if key in refs else model_prediction(joblib.load(folder/(key+".joblib")),x,refs)
        total += weight*np.asarray(part)
    return total


def fit(folder, inputs, previous, signed, threads):
    train, x, refs = combine(inputs,"d1","train","train")
    val, vx, vr = combine(inputs,"d1","val","score")
    refs["previous_civil"] = previous(x,refs)
    vr["previous_civil"] = previous(vx,vr)
    pred = vr[["previous_civil","extended_physics"]].copy()
    recent = [col for col in x if col.startswith(("extended_","jma_mean_")) or col in
              ("clear","sun_up","sun_east","sun_north","zone","recent","ir_physical","lead_hours")]
    learners = [
        ("weather_residual", recent,"previous_civil",HistGradientBoostingRegressor(
            max_iter=190,max_leaf_nodes=13,min_samples_leaf=45,learning_rate=.045,
            l2_regularization=8,max_bins=127,early_stopping=False,random_state=114)),
        ("weather_power", list(x),"extended_physics",CatBoostRegressor(iterations=440,depth=7,
            learning_rate=.055,l2_leaf_reg=8,random_seed=114,thread_count=threads,
            allow_writing_files=False,verbose=False))]
    trained = {}
    for key, columns, reference, learner in learners:
        learner.fit(x[columns], train.truth-refs[reference], sample_weight=np.where(train.step<=24,1.,.18))
        trained[key] = {"regressor":learner,"columns":columns,"reference":reference}
        pred[key] = model_prediction(trained[key],vx,vr)
    choices = choose(pred,Scoring(val),"d1")
    selected = choices[0]
    hashes = {}
    for key in selected["weights"]:
        if key in trained:
            name = key+".joblib"
            joblib.dump(trained[key],folder/name,compress=2)
            hashes[name] = file_hash(folder/name)
    table = folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in choices]).to_csv(table,index=False)
    save_json(folder/"frozen.json",{**selected,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table)})
    print(folder.parent.name,"validation",selected["candidate"],flush=True)


def weather_audit(dest, baseline):
    data = pd.read_csv(dest/"test_predictions.csv.gz",low_memory=False)
    read = lambda key:pd.to_datetime(data[key],format="mixed",utc=True)
    issue = read("issue_utc")
    for cyc,arrival in (("extended_cycle_utc","extended_latest_file_utc"),
                        ("extended_change_cycle_utc","extended_change_file_utc")):
        stamp, received = read(cyc), read(arrival)
        if (not stamp.isna().equals(received.isna()) or (received<stamp).any()
                or (stamp+pd.Timedelta(hours=6)>issue).any() or (received>issue).any()):
            raise ValueError("Extended JMA forecast used ahead of publication")
    target_cycle = read("extended_cycle_utc")
    if not data.extended_target_weather_present.equals(target_cycle.notna()):
        raise ValueError("Published extended forecast lacks its registered variables")
    mask = data.scored & data.observed.notna()
    valid = mask & target_cycle.notna()
    save_json(dest/"weather_cycle_audit.json",{"previous_civil_sha256":file_hash(baseline),
        "scored":int(mask.sum()),"previous_weather":int((mask&data.jma_target_weather_present).sum()),
        "extended_weather":int(valid.sum()),"target_00utc":int((valid&target_cycle.dt.hour.eq(0)).sum()),
        "target_12utc":int((valid&target_cycle.dt.hour.eq(12)).sum()),
        "minimum_cycle_age_hours":float((issue[valid]-target_cycle[valid]).dt.total_seconds().min()/3600.) if valid.any() else None,
        "minimum_publication_lead_hours":float((issue[valid]-read("extended_latest_file_utc")[valid]).dt.total_seconds().min()/3600.) if valid.any() else None})


def task_run(job):
    a, task = job
    group = f"gefcom_task_{task:02d}"
    rel = Path(group)/"d1"
    key = str(rel/"frozen.json")
    a.dataset = "gefcom"
    official = a.phase=="official"
    if official:
        sites, truth, _ = contest_sites(a.data,task)
    else:
        sites = load_sites(a.data,"gefcom",task)
        truth = a.data/f"gefcom2014_solar/Solar/Task {task}/train{task}.csv"
    seals = [json.loads((p/"selection.json").read_text()) for p in (a.prior_jma,a.panel,a.cfs)]
    specs, upstream = predecessors(a,group,"d1",seals,fingerprint(a,task))
    satellite = load_spec(a.previous_sat/rel,"models")
    area = load_spec(a.area/rel,"models")
    for cfg,root in ((satellite,a.previous_sat),(area,a.area)):
        seal = json.loads((root/"selection.json").read_text())
        if (len(seal)!=45 or seal[key]!=file_hash(root/key)
                or cfg["validation_sha256"]!=file_hash(root/rel/"validation_candidates.csv")):
            raise ValueError("Previous signed model selection changed")
    raw = json.loads(a.new_source.read_text())
    extended_hash = file_hash(a.new_weather)
    if (raw["sha256"]!=extended_hash or raw["original_12utc_sha256"]!=file_hash(a.jma)
            or raw["collector_sha256"]!=file_hash(Path(jma_cycles.__file__))):
        raise ValueError("Extended weather files differ from the collection record")
    check = {**upstream,**satellite["inputs"],"previous_satellite":file_hash(a.previous_sat/key),
             "satellite_seal":file_hash(a.previous_sat/"selection.json"),"radar_sha256":file_hash(a.echo),
             "source.json":file_hash(a.provenance),"radar_registration":file_hash(a.area_registration),
             **{p.name:file_hash(p) for p in (a.motion,a.raw_images,Path(radar.__file__),Path(radar_area.__file__),Path(radar_model.__file__))}}
    if any(area["inputs"].get(k)!=v for k,v in check.items()):
        raise ValueError("Original civil-time input chain changed")
    signed = {**area["inputs"],"area_fit":file_hash(a.area/key),"area_seal":file_hash(a.area/"selection.json"),
              "previous_civil_registration":file_hash(a.civil_registration),"weather_registration":file_hash(a.registration),
              "extended_jma":extended_hash,"extended_source":file_hash(a.new_source),
              "civil_day.py":file_hash(Path(civil_day.__file__)),"civil_weather_model.py":file_hash(Path(__file__))}
    folder = a.output/rel
    folder.mkdir(parents=True,exist_ok=True)
    freeze = folder/"frozen.json"
    cfg = None
    if freeze.exists():
        cfg = load_spec(folder,"models")
        if cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(folder/"validation_candidates.csv"):
            raise ValueError("Civil-weather selection differs from registered data or validation")
        if a.phase=="fit":return
    if a.phase!="fit":
        matrix = json.loads((a.output/"selection.json").read_text())
        if len(matrix)!=15 or cfg is None or matrix[key]!=file_hash(freeze):
            raise ValueError("All fifteen civil-time choices must be frozen before replay")
    cf, air, jp = RegionalForecast(a.archive), AirportReports(a.airport), JapanForecast(a.jma)
    ir, areas, extended = CloudArchive(a.motion), radar_area.AreaArchive(a.echo), jma_cycles.CycleArchive(a.new_weather)
    inputs = []
    for site,cells,j,loc in zip(sites,specs[2]["grid_indices"],specs[0]["cells"],satellite["cells"]):
        prior = SatelliteInputs(site,sites,cf,cells,air,jp,j,ir,loc,90)
        inputs.append(CivilWeatherInputs(RadarInputs(prior,areas,30),extended,j))
    def previous(x,refs):
        refs["previous_satellite"] = preceding(a,group,"d1",x,refs,specs,satellite)
        return ensemble(a.area/rel,area,x,refs)
    with threadpool_limits(limits=a.threads):
        if a.phase=="fit":
            fit(folder,inputs,previous,signed,a.threads)
            return
        branch = "official_rolling" if official else ""
        baseline = a.previous_civil/branch/rel
        previous_score = json.loads((baseline/"test.json").read_text())
        previous_audit = json.loads((baseline/"civil_audit.json").read_text())
        if (previous_score["selection_sha256"]!=signed["area_seal"] or
                previous_score["registration_sha256"]!=signed["previous_civil_registration"] or
                not previous_audit["actual_original_utc_reproduced"] or previous_audit["truth_sha256"]!=file_hash(truth)):
            raise ValueError("Civil reference does not match the raw meter or original verified replay")
        meta, x, refs = combine(inputs,"d1","test","export")
        refs["previous_civil"] = previous(x,refs)
        old_file = baseline/"test_predictions.csv.gz"
        paired(old_file,meta,refs.previous_civil.to_numpy(),sites[0].capacity)
        y = ensemble(folder,cfg,x,refs)
        dest = a.output/branch/rel
        dest.mkdir(parents=True,exist_ok=True)
        save_predictions(dest/"test_predictions.csv.gz",meta,y,sites[0],"d1")
        result = civil_day.verify(dest,truth,file_hash(a.output/"selection.json"),file_hash(a.registration))
        weather_audit(dest,old_file)
        print(task,a.phase,result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data","archive","airport","regional","cfs","panel","panel-registration","prior-jma","jma-registration",
                     "jma","motion","raw-images","previous-sat","area","area-registration","echo","provenance","registration",
                     "previous-civil","civil-registration","new-weather","new-source","output"):
        parser.add_argument("--"+argument,type=Path,required=True)
    parser.add_argument("--phase",choices=("fit","seal","test","official"),required=True)
    parser.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    parser.add_argument("--jobs",type=int,default=5)
    parser.add_argument("--threads",type=int,default=2)
    args = parser.parse_args()
    if args.phase=="seal":
        keys = [f"gefcom_task_{t:02d}/d1/frozen.json" for t in range(1,16)]
        save_json(args.output/"selection.json",{k:file_hash(args.output/k) for k in keys})
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(task_run,[(args,t) for t in args.tasks]))

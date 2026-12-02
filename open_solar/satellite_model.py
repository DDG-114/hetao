"""Validation-frozen MTSAT-2 cloud advection, compared on matched GEFCom forecast origins."""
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

from . import cloud_motion, jma, jma_inputs, jma_model, satellite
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


def old_forecast(args, group, name, x, refs, specs):
    japanese, panel, cfs, _ = specs
    result = np.zeros(len(x))
    for key, weight in japanese["weights"].items():
        if key == "previous_panel":
            values = jma_model.previous(panel, args.panel/group/name, args.cfs/group/name, cfs,
                                        args.regional/group/name, x, refs)
        elif key in refs:
            values = refs[key]
        else:
            values = model_prediction(joblib.load(args.prior_jma/group/name/(key+".joblib")), x, refs)
        result += weight*np.asarray(values)
    return result


def predecessors(args, group, name, seals, basic):
    roots = (args.prior_jma, args.panel, args.cfs, args.regional)
    folders = [root/group/name for root in roots]
    specs = [load_spec(f, key) for f, key in zip(folders, ("models","models","models","model_digests"))]
    hashes = [file_hash(f/"frozen.json") for f in folders]
    key = f"{group}/{name}/frozen.json"
    japanese, panel, cfs, regional = specs
    signed = japanese["inputs"]
    if (any(seal[key] != h for seal, h in zip(seals, hashes)) or regional["fingerprints"] != basic or
        cfs["inputs"]["frozen.json"] != hashes[3] or panel["inputs"]["cfs_freeze"] != hashes[2] or
        panel["inputs"]["regional_freeze"] != hashes[3] or signed["panel_freeze"] != hashes[1] or
        any(signed.get(k) != h for k,h in panel["inputs"].items())):
        raise ValueError("The earlier validation-frozen weights differ")
    upstream = {args.archive.name:file_hash(args.archive), args.airport.name:file_hash(args.airport),
                args.panel_registration.name:file_hash(args.panel_registration),
                "registration_jma":file_hash(args.jma_registration), "jma_archive":file_hash(args.jma),
                "jma_model.py":file_hash(Path(jma_model.__file__)), "jma.py":file_hash(Path(jma.__file__)),
                "jma_inputs.py":file_hash(Path(jma_inputs.__file__)),
                "cfs_selection":file_hash(args.cfs/"selection.json"), "panel_seal":file_hash(args.panel/"selection.json")}
    for filename in ("airport.py","audit.py","panel.py","panel_model.py","cfs_model.py","official_month.py","contest_replay.py"):
        upstream[filename] = file_hash(Path(__file__).with_name(filename))
    if any(signed.get(k) != v for k,v in upstream.items()):
        raise ValueError("The archived forecasts, calibration, or input code differs from the JMA experiment")
    return specs, {**basic, **upstream, **dict(zip(("jma_freeze","panel_freeze","cfs_freeze","regional_freeze"),hashes))}


def fit(folder, inputs, name, old, signed, cells, threads):
    tr, x, refs = combine(inputs, name, "train", "train")
    vm, vx, vr = combine(inputs, name, "val", "score")
    pred = vr[["ir_cloud"]].copy()
    pred["previous_jma"] = old(vx, vr)
    ref = "tilted_persistence" if name == "near" else "ir_cloud"
    first, end = product(inputs[0].s, name)[1:]
    weights = np.where((tr.step>first)&(tr.step<=end), 1., .18)
    models = {}
    for key, estimator in (
        ("ir_tree", HistGradientBoostingRegressor(max_iter=240,max_leaf_nodes=25,min_samples_leaf=35,
            max_bins=127,l2_regularization=5.,learning_rate=.052,early_stopping=False,random_state=114)),
        ("ir_cat", CatBoostRegressor(iterations=430,depth=7,learning_rate=.055,random_seed=114,
            l2_leaf_reg=7,allow_writing_files=False,verbose=False,thread_count=threads))):
        estimator.fit(x, tr.truth.to_numpy()-refs[ref].to_numpy(), sample_weight=weights)
        models[key] = {"regressor":estimator,"columns":list(x.columns),"reference":ref}
        pred[key] = model_prediction(models[key], vx, vr)
    comparison = choose(pred, Scoring(vm), name)
    chosen, hashes = comparison[0], {}
    for key in chosen["weights"]:
        if key in models:
            file = folder/(key+".joblib")
            joblib.dump(models[key], file, compress=2)
            hashes[file.name] = file_hash(file)
    table = folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in comparison]).to_csv(table,index=False)
    save_json(folder/"frozen.json", {**chosen,"models":hashes,"inputs":signed,"cells":cells,
        "locations":[[[float(satellite.LAT[r]),float(satellite.LON[c])] for r,c in site] for site in cells],
        "validation_sha256":file_hash(table)})
    print(folder.parent.name, name, "validation", chosen["candidate"], chosen["rmse_accuracy"], flush=True)


def paired(old_file, meta, predicted, capacity):
    ref = pd.read_csv(old_file, usecols=["zone","issue_utc","step","target_start_utc","prediction"])
    if len(ref) != len(meta) or not np.array_equal(ref.zone,meta.zone) or not np.array_equal(ref.step,meta.step):
        raise ValueError("Earlier forecasts do not share the same sites, leads, and forecast origins")
    for key in ("issue_utc","target_start_utc"):
        if not np.array_equal(pd.DatetimeIndex(pd.to_datetime(ref[key],utc=True)).as_unit("s").asi8,meta[key]):
            raise ValueError("Earlier forecast or target times changed")
    np.testing.assert_allclose(predicted*capacity,ref.prediction,rtol=0,atol=2e-7*capacity)


def check_times(dest, delay):
    verify_observation_times(dest,60)
    df = pd.read_csv(dest/"test_predictions.csv.gz",usecols=["issue_utc","ir_scan_utc","ir_buffer_minutes",
        "jma_cycle_utc","jma_file_available_utc","jma_target_weather_present","scored","observed"])
    dt = lambda key: pd.to_datetime(df[key],utc=True,format="mixed")
    issue, scan, cycle, received = (dt(k) for k in ("issue_utc","ir_scan_utc","jma_cycle_utc","jma_file_available_utc"))
    age = (issue-scan).dt.total_seconds()/60
    scored = df.scored & df.observed.notna()
    if ((age<delay).any() or (age>delay+240).any() or not df.ir_buffer_minutes.eq(delay).all() or
        (received>issue).any() or (cycle+pd.Timedelta(hours=6)>issue).any() or
        not received.notna().equals(cycle.notna()) or (df.jma_target_weather_present & received.isna()).any()):
        raise ValueError("A satellite scan or operational forecast missed the issue-time limit")
    save_json(dest/"satellite_audit.json", {"buffer_minutes":delay,"scoring_points":int(scored.sum()),
        "scoring_points_with_scan":int((scored&scan.notna()).sum()),"paired_jma_reproduced":True,
        "minimum_age_minutes":float(age.min()) if scan.notna().any() else None,"checked_jma_cycle_hours":6})


def run_task(job):
    args,task = job
    args.dataset = "gefcom"
    external = args.phase=="official"
    truth = clock = None
    if external:
        sites,truth,clock = contest_sites(args.data,task)
    else:
        sites = load_sites(args.data,"gefcom",task)
    basic = fingerprint(args,task)
    seals = [json.loads((p/"selection.json").read_text()) for p in (args.prior_jma,args.panel,args.cfs)]
    if any(len(seal)!=45 for seal in seals):
        raise ValueError("Incomplete preceding validation matrix")
    motion, japanese = CloudArchive(args.motion), JapanForecast(args.jma)
    region, airport = RegionalForecast(args.archive), AirportReports(args.airport)
    group = f"gefcom_task_{task:02d}"
    extra = {p.name:file_hash(p) for p in (args.motion,args.raw_images,Path(__file__),Path(cloud_motion.__file__),
        Path(satellite.__file__))}
    with np.load(args.motion) as field:
        if field["source_sha256"].item()!=extra[args.raw_images.name]:
            raise ValueError("The motion fields and original cloud mosaic differ")
    extra.update(satellite_registration=file_hash(args.registration),jma_selection=file_hash(args.prior_jma/"selection.json"))
    delay = 180 if args.phase=="delay" else 90
    matrix = None if args.phase=="fit" else json.loads((args.output/"selection.json").read_text())
    cells = [motion.select(s) for s in sites] if args.phase=="fit" else None
    with threadpool_limits(limits=args.threads):
        for name in PRODUCTS:
            specs, prior = predecessors(args,group,name,seals,basic)
            signed = {**prior,**extra}
            folder = args.output/group/name
            folder.mkdir(parents=True,exist_ok=True)
            freeze = folder/"frozen.json"
            selected = None
            if freeze.exists():
                selected = load_spec(folder,"models")
                if (selected["inputs"]!=signed or
                    selected["validation_sha256"]!=file_hash(folder/"validation_candidates.csv")):
                    raise ValueError("Satellite validation data or inputs changed")
            if args.phase=="fit" and selected:
                continue
            if args.phase!="fit":
                if len(matrix)!=45 or matrix[f"{group}/{name}/frozen.json"]!=file_hash(freeze):
                    raise ValueError("Satellite replay requires the complete frozen matrix")
                cells = selected["cells"]
            inputs = [SatelliteInputs(s,sites,region,idx,airport,japanese,base,motion,locations,delay)
                for s,idx,base,locations in zip(sites,specs[2]["grid_indices"],specs[0]["cells"],cells)]
            def old(x,refs):
                return old_forecast(args,group,name,x,refs,specs)
            if args.phase=="fit":
                fit(folder,inputs,name,old,signed,cells,args.threads)
                continue
            meta,x,refs = combine(inputs,name,"test","export")
            y = np.zeros(len(meta))
            refs["previous_jma"] = old(x,refs)
            prev = args.prior_jma/("official_rolling" if external else "")/group/name/"test_predictions.csv.gz"
            paired(prev,meta,refs.previous_jma.to_numpy(),sites[0].capacity)
            for k,w in selected["weights"].items():
                v = refs[k] if k in refs else model_prediction(joblib.load(folder/(k+".joblib")),x,refs)
                y += w*np.asarray(v)
            root = args.output/{"official":"official_rolling","delay":"delay180","test":""}[args.phase]
            dest = root/group/name
            dest.mkdir(parents=True,exist_ok=True)
            first,last = product(sites[0],name)[1:]
            mask = (meta.step>first)&(meta.step<=last)
            scores = Scoring(meta[mask]).metrics(y[mask])
            save_predictions(dest/"test_predictions.csv.gz",meta,y,sites[0],name)
            metadata = {"selection_sha256":file_hash(args.output/"selection.json")}
            if external:
                metadata.update(solution_sha256=file_hash(truth),clock_sha256=file_hash(clock))
            save_json(dest/"test.json",{**scores,**metadata})
            check_times(dest,delay)
            checked = audit(root,args.data,"gefcom",task,name,truth_csv=truth if external else None)
            print(task,name,args.phase,checked["rmse_accuracy"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["fit","seal","test","official","delay"],required=True)
    p.add_argument("--output",type=Path,required=True)
    inputs = ("data","archive","airport","regional","cfs","panel","panel-registration","jma","prior-jma",
              "jma-registration","registration","motion","raw-images")
    for k in inputs:
        p.add_argument("--"+k,type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    if args.phase=="seal":
        files=[args.output/f"gefcom_task_{task:02d}"/name/"frozen.json" for task in range(1,16) for name in PRODUCTS]
        manifest={str(f.relative_to(args.output)):file_hash(f) for f in files}
        dest=args.output/"selection.json"
        if dest.exists() and json.loads(dest.read_text())!=manifest:
            raise ValueError("Existing selection differs")
        save_json(dest,manifest)
        return
    if not all(getattr(args,k.replace("-","_")) for k in inputs):
        p.error("Source files, model directories and experimental registrations are required")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_task,[(args,t) for t in range(1,16)]))


if __name__=="__main__":
    main()

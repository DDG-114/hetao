"""Freeze panel and METAR candidates, then replay checked forecasts on GEFCom2014."""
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

from .airport import AirportReports
from .audit import audit
from .cfs_model import RegionalForecast, prior_prediction
from .data import load_sites
from .features import product
from .official_month import replay_sites
from .panel import PanelInputs
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions

PRODUCTS = ("near", "4h", "d1")


def load_spec(folder, field):
    freeze = folder/"frozen.json"
    spec = json.loads(freeze.read_text())
    if any(file_hash(folder/k)!=v for k,v in spec[field].items()):
        raise ValueError(f"Model weights changed in {folder}")
    return spec


def incumbent(cfs, spec, regional, x, refs):
    values = np.zeros(len(x))
    for k, weight in spec["weights"].items():
        if k == "regional_first":
            p = prior_prediction(regional,x,refs)
        elif k in refs:
            p = refs[k].to_numpy()
        else:
            p = model_prediction(joblib.load(cfs/(k+".joblib")),x,refs)
        values += weight*np.asarray(p)
    return values


def fit(folder, inputs, name, cfs, upstream, regional, signature, threads):
    if (folder/"frozen.json").exists():
        existing = load_spec(folder,"models")
        if existing["inputs"]!=signature:
            raise ValueError(f"Input changed in {folder}")
        return
    tr, x, r = combine(inputs,name,"train","train")
    va, vx, vr = combine(inputs,name,"val","score")
    pred = vr[["tilted_physics","tilted_cfs","tilted_persistence"]].copy()
    pred["previous_cfs"] = incumbent(cfs,upstream,regional,vx,vr)
    reference = "tilted_persistence" if name=="near" else "tilted_cfs"
    columns = list(x.columns)
    # Train on all outputs with extra weight on the contest's scored lead.
    first, end = product(inputs[0].s,name)[1:]
    weights = np.where((tr.step>first)&(tr.step<=end),1.,.18)
    residual = tr.truth.to_numpy()-r[reference].to_numpy()
    models = {}
    for key, keep, estimator in (
        ("orientation_tree",[k for k in columns if not k.startswith("airport_")],
            HistGradientBoostingRegressor(max_iter=240,max_leaf_nodes=24,min_samples_leaf=30,
                max_bins=127,learning_rate=.055,l2_regularization=4,early_stopping=False,random_state=114)),
        ("metar_tree",columns,
            HistGradientBoostingRegressor(max_iter=240,max_leaf_nodes=24,min_samples_leaf=30,
                max_bins=127,learning_rate=.055,l2_regularization=4,early_stopping=False,random_state=114)),
        ("metar_cat",columns,CatBoostRegressor(iterations=450,depth=7,learning_rate=.055,
             l2_leaf_reg=7,random_seed=114,allow_writing_files=False,verbose=False,thread_count=threads))):
        estimator.fit(x[keep],residual,sample_weight=weights)
        models[key] = {"regressor":estimator,"reference":reference,"columns":keep}
        pred[key] = model_prediction(models[key],vx,vr)
    results = choose(pred,Scoring(va),name)
    best = results[0]
    hashes = {}
    for key in best["weights"]:
        if key in models:
            file = folder/(key+".joblib")
            joblib.dump(models[key],file,compress=2)
            hashes[file.name] = file_hash(file)
    pd.DataFrame([{k:v for k,v in candidate.items() if k!="weights"} for candidate in results]).to_csv(
        folder/"validation_candidates.csv",index=False)
    save_json(folder/"frozen.json",{**best,"inputs":signature,"models":hashes,
                                    "validation_table_sha256":file_hash(folder/"validation_candidates.csv")})
    print(folder.parent.name,name,"validation",best["candidate"],best["rmse_accuracy"],flush=True)


def verify_observation_times(folder, delay):
    df = pd.read_csv(folder/"test_predictions.csv.gz",
                    usecols=["issue_utc","airport_observation_utc","airport_buffer_minutes","scored"])
    issue = pd.to_datetime(df.issue_utc,utc=True,format="mixed")
    obs = pd.to_datetime(df.airport_observation_utc,utc=True,format="mixed")
    elapsed = (issue-obs).dt.total_seconds()/60
    if not df.airport_buffer_minutes.eq(delay).all() or (elapsed<delay).any() or (elapsed>delay+180).any():
        raise ValueError(f"Airport archive timing mismatch for {folder}")
    present = df.scored & obs.notna()
    if not present.any():
        raise ValueError("Scoring window has no usable archived airport report")
    save_json(folder/"airport_audit.json",{"buffer_minutes":delay,"scoring_rows_with_reports":int(present.sum()),
              "scoring_rows":int(df.scored.sum()),"min_observation_age_minutes":float(elapsed[present].min()),
              "max_observation_age_minutes":float(elapsed[present].max())})


def run_task(job):
    args, task = job
    args.dataset = "gefcom"
    june = args.phase == "june"
    solution = args.data/"gefcom2014_solar/Solar/Solution to Task 15/Solution to Task 15.csv"
    sites = replay_sites(args.data,solution) if june else load_sites(args.data,"gefcom",task)
    cfs_archive, airports = RegionalForecast(args.archive), AirportReports(args.airport)
    base = fingerprint(args,task)
    source = Path(__file__).parent
    common = {**base, **{f.name:file_hash(f) for f in (args.registration,args.archive,args.airport,
              source/"airport.py",source/"panel.py",Path(__file__),source/"cfs_model.py",
              source/"official_month.py",source/"audit.py")}}
    group = f"gefcom_task_{task:02d}"
    cfs_seal = json.loads((args.cfs/"selection.json").read_text())
    output = args.output
    delay = 180 if args.phase=="delay" else 60
    with threadpool_limits(limits=args.threads):
        for name in PRODUCTS:
            regional, cfs = args.regional/group/name, args.cfs/group/name
            r = load_spec(regional,"model_digests")
            upstream = load_spec(cfs,"models")
            cfs_sha = file_hash(cfs/"frozen.json")
            if (r["fingerprints"]!=base or cfs_seal[f"{group}/{name}/frozen.json"]!=cfs_sha or
                upstream["inputs"]["frozen.json"]!=file_hash(regional/"frozen.json") or
                upstream["inputs"][args.archive.name]!=common[args.archive.name] or
                upstream["inputs"]["cfs_model.py"]!=common["cfs_model.py"]):
                raise ValueError("CFS or its regional input differs from the validated chain")
            signature = {**common,"regional_freeze":file_hash(regional/"frozen.json"),"cfs_freeze":cfs_sha,
                         "cfs_selection":file_hash(args.cfs/"selection.json")}
            inputs = [PanelInputs(s,sites,cfs_archive,idx,airports,delay)
                      for s,idx in zip(sites,upstream["grid_indices"])]
            folder = output/group/name
            folder.mkdir(parents=True,exist_ok=True)
            if args.phase=="fit":
                fit(folder,inputs,name,cfs,upstream,regional,signature,args.threads)
                continue
            chosen = load_spec(folder,"models")
            seal = output/"selection.json"
            matrix = json.loads(seal.read_text())
            if (len(matrix)!=45 or matrix[f"{group}/{name}/frozen.json"]!=file_hash(folder/"frozen.json") or
                chosen["inputs"]!=signature or chosen["validation_table_sha256"]!=file_hash(folder/"validation_candidates.csv")):
                raise ValueError("Panel selection or source changed")
            meta,x,refs = combine(inputs,name,"test","export")
            pred = np.zeros(len(meta))
            for key,w in chosen["weights"].items():
                if key=="previous_cfs":
                    value = incumbent(cfs,upstream,regional,x,refs)
                elif key in refs:
                    value = refs[key].to_numpy()
                else:
                    value = model_prediction(joblib.load(folder/(key+".joblib")),x,refs)
                pred += w*np.asarray(value)
            first,end = product(sites[0],name)[1:]
            mask = (meta.step>first)&(meta.step<=end)
            scores = Scoring(meta[mask]).metrics(pred[mask])
            root = output/"official_june" if june else (output/"delay180" if args.phase=="delay" else output)
            dest = root/group/name
            dest.mkdir(parents=True,exist_ok=True)
            save_predictions(dest/"test_predictions.csv.gz",meta,pred,sites[0],name)
            record = {**scores,"selection_sha256":file_hash(seal),"buffer_minutes":delay}
            if june:
                record["solution_sha256"] = file_hash(solution)
            save_json(dest/"test.json",record)
            verify_observation_times(dest,delay)
            measured = audit(root,args.data,"gefcom",task,name,truth_csv=solution if june else None)
            print(group,name,measured["rmse_accuracy"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["fit","seal","test","june","delay"],required=True)
    p.add_argument("--output",type=Path,required=True)
    for flag in ("data","archive","airport","regional","cfs","registration"):
        p.add_argument("--"+flag,type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--threads",type=int,default=3)
    args = p.parse_args()
    if args.phase=="seal":
        seal = args.output/"selection.json"
        if seal.exists():
            raise FileExistsError(seal)
        files = [args.output/f"gefcom_task_{task:02d}"/h/"frozen.json" for task in range(1,16) for h in PRODUCTS]
        save_json(seal,{str(f.relative_to(args.output)):file_hash(f) for f in files})
        return
    if not all((args.data,args.archive,args.airport,args.regional,args.cfs,args.registration)):
        p.error("All data, weather, registration and earlier model directories are required")
    tasks = [15] if args.phase=="june" else range(1,16)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_task,[(args,t) for t in tasks]))


if __name__=="__main__":
    main()

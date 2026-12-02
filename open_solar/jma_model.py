"""Compare the historical JMA forecast against the frozen 60-minute METAR experiment."""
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

from . import airport, audit as raw_audit, cfs_model, contest_replay, jma, jma_inputs, official_month, panel, panel_model
from .airport import AirportReports
from .cfs_model import RegionalForecast
from .contest_replay import contest_sites
from .data import load_sites
from .features import product
from .jma_inputs import JapanForecast, JapanInputs
from .panel_model import PRODUCTS, incumbent, load_spec, verify_observation_times
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions


def previous(spec,path,cfs,cspec,regional,x,refs):
    result = np.zeros(len(x))
    for name,weight in spec["weights"].items():
        if name=="previous_cfs":
            value = incumbent(cfs,cspec,regional,x,refs)
        elif name in refs:
            value = refs[name].to_numpy()
        else:
            value = model_prediction(joblib.load(path/(name+".joblib")),x,refs)
        result += weight*np.asarray(value)
    return result


def run_task(job):
    args,task = job
    args.dataset = "gefcom"
    external = args.phase=="official"
    if external:
        sites,truth,clock = contest_sites(args.data,task)
    else:
        sites = load_sites(args.data,"gefcom",task)
    japanese = JapanForecast(args.jma)
    region,air = RegionalForecast(args.archive),AirportReports(args.airport)
    group = f"gefcom_task_{task:02d}"
    panel_seal = json.loads((args.panel/"selection.json").read_text())
    cfs_seal = json.loads((args.cfs/"selection.json").read_text())
    basic = fingerprint(args,task)
    common = {**basic,**{p.name:file_hash(p) for p in (args.archive,args.airport,args.panel_registration,
            *[Path(m.__file__) for m in (panel,panel_model,airport,cfs_model,official_month,raw_audit)])}}
    indices = [japanese.selection(s) for s in sites] if args.phase=="fit" else None
    with threadpool_limits(limits=args.threads):
        for name in PRODUCTS:
            ident = f"{group}/{name}/frozen.json"
            pm,cfs,regional = args.panel/group/name,args.cfs/group/name,args.regional/group/name
            old,cspec,rspec = load_spec(pm,"models"),load_spec(cfs,"models"),load_spec(regional,"model_digests")
            cfs_hash,regional_hash = file_hash(cfs/"frozen.json"),file_hash(regional/"frozen.json")
            original = {**common,"regional_freeze":regional_hash,"cfs_freeze":cfs_hash,
                        "cfs_selection":file_hash(args.cfs/"selection.json")}
            if (old["inputs"]!=original or panel_seal[ident]!=file_hash(pm/"frozen.json") or
                cfs_seal[ident]!=cfs_hash or cspec["inputs"]["frozen.json"]!=regional_hash or
                rspec["fingerprints"]!=basic or len(panel_seal)!=45 or len(cfs_seal)!=45):
                raise ValueError("Earlier predictors or their full validation seals changed")
            signed = {**original,"panel_freeze":file_hash(pm/"frozen.json"),"panel_seal":file_hash(args.panel/"selection.json"),
                "jma_archive":file_hash(args.jma),"registration_jma":file_hash(args.registration),
                **{p.name:file_hash(p) for p in (Path(__file__),Path(jma_inputs.__file__),Path(jma.__file__),
                                                   Path(contest_replay.__file__))}}
            out = args.output/group/name
            out.mkdir(parents=True,exist_ok=True)
            sealed = out/"frozen.json"
            if args.phase=="fit" and sealed.exists():
                check = load_spec(out,"models")
                if check["inputs"]!=signed:
                    raise ValueError("Cannot reuse a fit with different source data")
                continue
            if args.phase!="fit":
                check = load_spec(out,"models")
                seal = json.loads((args.output/"selection.json").read_text())
                if (check["inputs"]!=signed or len(seal)!=45 or seal[ident]!=file_hash(sealed) or
                    check["validation_sha256"]!=file_hash(out/"validation_candidates.csv")):
                    raise ValueError("JMA forecasts need a complete unaltered validation seal")
                indices = check["cells"]
            inputs = [JapanInputs(s,sites,region,idx,air,japanese,selected)
                      for s,idx,selected in zip(sites,cspec["grid_indices"],indices)]
            if args.phase=="fit":
                tr,x,refs = combine(inputs,name,"train","train")
                vm,vx,vr = combine(inputs,name,"val","score")
                pred = vr[["jma_cloud","jma_change"]].copy()
                pred["previous_panel"] = previous(old,pm,cfs,cspec,regional,vx,vr)
                ref = "tilted_persistence" if name=="near" else "jma_cloud"
                first,last = product(sites[0],name)[1:]
                weights = np.where((tr.step>first)&(tr.step<=last),1.,.18)
                models = {}
                for key,est in (
                    ("jma_tree",HistGradientBoostingRegressor(max_iter=235,max_leaf_nodes=25,min_samples_leaf=35,
                        max_bins=127,l2_regularization=4.,learning_rate=.054,early_stopping=False,random_state=114)),
                    ("jma_cat",CatBoostRegressor(iterations=430,depth=7,learning_rate=.055,random_seed=114,
                        l2_leaf_reg=6,allow_writing_files=False,verbose=False,thread_count=args.threads))):
                    est.fit(x,tr.truth.to_numpy()-refs[ref].to_numpy(),sample_weight=weights)
                    models[key] = {"regressor":est,"columns":list(x.columns),"reference":ref}
                    pred[key] = model_prediction(models[key],vx,vr)
                candidates = choose(pred,Scoring(vm),name)
                best,hashes = candidates[0],{}
                for key in best["weights"]:
                    if key in models:
                        f=out/(key+".joblib")
                        joblib.dump(models[key],f,compress=2)
                        hashes[f.name]=file_hash(f)
                table = out/"validation_candidates.csv"
                pd.DataFrame([{k:v for k,v in c.items() if k!="weights"} for c in candidates]).to_csv(table,index=False)
                save_json(sealed,{**best,"models":hashes,"inputs":signed,"cells":indices,
                    "validation_sha256":file_hash(table),"locations":[[[float(japanese.lat[i]),float(japanese.lon[i])]
                        for i in sel] for sel in indices]})
                print(task,name,"validation",best["candidate"],best["rmse_accuracy"],flush=True)
                continue
            meta,x,refs = combine(inputs,name,"test","export")
            pred = np.zeros(len(meta))
            for key,weight in check["weights"].items():
                if key=="previous_panel":
                    y = previous(old,pm,cfs,cspec,regional,x,refs)
                elif key in refs:
                    y = refs[key].to_numpy()
                else:
                    y = model_prediction(joblib.load(out/(key+".joblib")),x,refs)
                pred += weight*np.asarray(y)
            first,last = product(sites[0],name)[1:]
            score = (meta.step>first)&(meta.step<=last)
            metrics = Scoring(meta[score]).metrics(pred[score])
            root = args.output/"official_rolling" if external else args.output
            dest = root/group/name
            dest.mkdir(parents=True,exist_ok=True)
            save_predictions(dest/"test_predictions.csv.gz",meta,pred,sites[0],name)
            metadata = {"selection_sha256":file_hash(args.output/"selection.json")}
            if external:
                metadata.update(solution_sha256=file_hash(truth),clock_sha256=file_hash(clock))
            save_json(dest/"test.json",{**metrics,**metadata})
            verify_observation_times(dest,60)
            view = pd.read_csv(dest/"test_predictions.csv.gz",usecols=["issue_utc","jma_file_available_utc",
                "jma_cycle_utc","jma_target_weather_present","scored"])
            issue = pd.to_datetime(view.issue_utc,utc=True)
            available = pd.to_datetime(view.jma_file_available_utc,utc=True,format="mixed")
            cycle = pd.to_datetime(view.jma_cycle_utc,utc=True,format="mixed")
            if ((available>issue).any() or (cycle+pd.Timedelta(hours=6)>issue).any() or
                not available.notna().equals(cycle.notna()) or (view.jma_target_weather_present&available.isna()).any()):
                raise ValueError("JMA forecast was not yet filed or released")
            save_json(dest/"jma_audit.json",{"scoring_points":int(view.scored.sum()),
                "scoring_points_with_target_weather":int((view.scored&view.jma_target_weather_present).sum()),
                "earliest_hours_from_archive_to_issue":float(((issue-available).dt.total_seconds()/3600).min()),
                "checked_cycle_delay_hours":6})
            audit = raw_audit.audit(root,args.data,"gefcom",task,name,truth_csv=truth if external else None)
            print(task,name,audit["rmse_accuracy"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["fit","seal","test","official"],required=True)
    p.add_argument("--output",type=Path,required=True)
    keys = ("data","archive","airport","regional","cfs","panel","panel-registration","jma","registration")
    for k in keys:
        p.add_argument("--"+k,type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--threads",type=int,default=3)
    args = p.parse_args()
    if args.phase=="seal":
        dest = args.output/"selection.json"
        if dest.exists():
            raise FileExistsError(dest)
        files = [args.output/f"gefcom_task_{task:02d}"/name/"frozen.json" for task in range(1,16) for name in PRODUCTS]
        save_json(dest,{str(f.relative_to(args.output)):file_hash(f) for f in files})
        return
    if not all(getattr(args,k.replace("-","_")) for k in keys):
        p.error("Source files, model directories and experiment registrations are required")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_task,[(args,t) for t in range(1,16)]))


if __name__=="__main__":
    main()

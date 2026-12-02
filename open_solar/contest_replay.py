"""Replay the 15 frozen GEFCom models on consecutive, non-overlapping contest months."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import airport, audit as raw_audit, cfs_model, official_month, panel, panel_model
from .airport import AirportReports
from .cfs_model import RegionalForecast
from .data import ECMWF_COLS, _padded, ecmwf_increment, geometry, load_sites
from .features import product
from .official_month import FinalMonthSite
from .panel import PanelInputs
from .panel_model import PRODUCTS, incumbent, load_spec, verify_observation_times
from .run import Scoring, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions


def read_intervals(file, columns):
    frame = pd.read_csv(file,usecols=["ZONEID","TIMESTAMP",*columns])
    frame["time"] = pd.to_datetime(frame.pop("TIMESTAMP"),format="%Y%m%d %H:%M",utc=True)-pd.Timedelta(hours=1)
    indexed = frame.set_index(["ZONEID","time"]).sort_index()
    if indexed.index.has_duplicates:
        raise ValueError(f"Repeated meter interval in {file}")
    return indexed


def contest_sites(data, task):
    root = data/"gefcom2014_solar/Solar"
    current = root/f"Task {task}"
    solution = (root/f"Task {task+1}"/f"train{task+1}.csv" if task<15 else
                root/"Solution to Task 15/Solution to Task 15.csv")
    clock_file = current/f"benchmark{task:02d}.csv"
    # Only the benchmark clock is used. Forecasts and thresholds are never derived from benchmark values.
    clock = read_intervals(clock_file,[])
    observations = read_intervals(solution,["POWER"])
    weather = read_intervals(current/f"predictors{task}.csv",ECMWF_COLS)
    sites = []
    for s in load_sites(data,"gefcom",task):
        ix = clock.xs(s.zone).index
        start = s.time[s.n]
        end = start+pd.offsets.MonthBegin(1)
        expected = pd.date_range(start,end,freq="h",inclusive="left")
        if start.day!=1 or start.hour!=0 or not ix.equals(expected):
            raise ValueError("Benchmark must contain exactly the calendar month after task training")
        if task<15:
            historical = observations.xs(s.zone).POWER.reindex(s.time[:s.n]).to_numpy()
            np.testing.assert_allclose(historical,s.power[:s.n],rtol=0,atol=1e-12,equal_nan=True)
        measured = observations.xs(s.zone).POWER.reindex(expected)
        if not measured.notna().any():
            raise ValueError(f"No released power for task {task}, zone {s.zone}")
        n = s.n+len(expected)
        ix_out = _padded(pd.date_range(s.time[0],expected[-1],freq="h"))
        power = np.full(len(ix_out),np.nan)
        power[:s.n],power[s.n:n] = s.power[:s.n],measured.to_numpy()
        wx = ecmwf_increment(weather.xs(s.zone).reindex(ix_out))
        sun = geometry(ix_out,s.step,power,s.cuts[0],wx)
        np.testing.assert_equal(sun[:s.n],s.solar[:s.n])
        np.testing.assert_equal(wx[:s.n],s.ecmwf[:s.n])
        sites.append(FinalMonthSite(s.dataset,s.zone,s.capacity,ix_out,power,n,s.step,
                                    sun,ecmwf=wx,june_start=s.n))
    return sites,solution,clock_file


def forecast(job):
    args,task = job
    group = f"gefcom_task_{task:02d}"
    args.dataset = "gefcom"
    sites, truth, clock = contest_sites(args.data,task)
    archive,reports = RegionalForecast(args.archive),AirportReports(args.airport)
    seal = json.loads((args.frozen/"selection.json").read_text())
    upstream_seal = json.loads((args.cfs/"selection.json").read_text())
    source_hash = fingerprint(args,task)
    common = {**source_hash, **{p.name:file_hash(p) for p in
            (args.archive,args.airport,args.registration,*[Path(m.__file__) for m in
             (airport,panel,panel_model,cfs_model,official_month,raw_audit)])}}
    if len(seal)!=45 or len(upstream_seal)!=45:
        raise ValueError("Expected all 45 model choices before rolling replay")
    with threadpool_limits(limits=args.threads):
        for name in PRODUCTS:
            path, regional, cfs = args.frozen/group/name,args.regional/group/name,args.cfs/group/name
            frozen, upstream, original = load_spec(path,"models"),load_spec(cfs,"models"),load_spec(regional,"model_digests")
            label = f"{group}/{name}/frozen.json"
            cfs_sha = file_hash(cfs/"frozen.json")
            old_sha = file_hash(regional/"frozen.json")
            expected = {**common,"cfs_selection":file_hash(args.cfs/"selection.json"),
                        "regional_freeze":old_sha,"cfs_freeze":cfs_sha}
            if (seal[label]!=file_hash(path/"frozen.json") or expected!=frozen["inputs"] or
                upstream_seal[label]!=cfs_sha or upstream["inputs"]["frozen.json"]!=old_sha or
                original["fingerprints"]!=source_hash):
                raise ValueError("Models, observation source or fitting code differs from the frozen run")
            inputs = [PanelInputs(s,sites,archive,i,reports,60) for s,i in zip(sites,upstream["grid_indices"])]
            meta,x,refs = combine(inputs,name,"test","export")
            pred = np.zeros(len(meta))
            for key,weight in frozen["weights"].items():
                if key=="previous_cfs":
                    part = incumbent(cfs,upstream,regional,x,refs)
                elif key in refs:
                    part = refs[key].to_numpy()
                else:
                    part = model_prediction(joblib.load(path/(key+".joblib")),x,refs)
                pred += weight*np.asarray(part)
            first,last = product(sites[0],name)[1:]
            score = (meta.step>first)&(meta.step<=last)
            metrics = Scoring(meta[score]).metrics(pred[score])
            dest = args.output/group/name
            dest.mkdir(parents=True,exist_ok=True)
            save_predictions(dest/"test_predictions.csv.gz",meta,pred,sites[0],name)
            save_json(dest/"test.json",{**metrics,"official_month":sites[0].time[sites[0].june_start].strftime("%Y-%m"),
                "solution_sha256":file_hash(truth),"benchmark_clock_sha256":file_hash(clock),
                "selection_sha256":file_hash(args.frozen/"selection.json"),
                "registration_sha256":file_hash(args.rolling_registration),"replay_source_sha256":file_hash(Path(__file__))})
            verify_observation_times(dest,60)
            checked = raw_audit.audit(args.output,args.data,"gefcom",task,name,truth_csv=truth)
            print(group,name,checked["rmse_accuracy"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("data","archive","airport","regional","cfs","frozen","registration","rolling-registration","output"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(forecast,[(args,t) for t in range(1,16)]))

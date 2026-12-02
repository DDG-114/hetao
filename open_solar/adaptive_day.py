"""Causally update a Stanford ensemble from previously observed daylight errors."""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import day_analogue as day
from . import mos_model, ndfd_model, point_model
from .audit import audit
from .data import utc_seconds
from .features import windows
from .run import Scoring, file_hash, save_json, save_predictions


METHODS = ("coastal", "mos", "ndfd", "analogue")
PRIOR = np.array([.70,.10,.10,.10])


class ForecastProfiles:
    def __init__(self, a):
        self.options = a
        self.source = ndfd_model.Upstream(a)
        self.meter = day.library_meter(a.data)
        self.guidance, self.grid, self.analogues = (ndfd_model.saved(getattr(a,key+"_fit"))
                                                     for key in ("mos","ndfd","analogue"))
        station = copy(a)
        station.registration = a.mos_registration
        if self.guidance["inputs"]!=mos_model.signature(station) or self.grid["inputs"]!=self.source.signed:
            raise ValueError("Changed airport or grid inputs since validation")
        if self.analogues["inputs"]!=day.input_signature(a,self.source):
            raise ValueError("Changed weather analogue inputs since validation")
        self.library = joblib.load(a.analogue_fit/"analogues.joblib")
        self.ndfd_models = {name[:-7]:joblib.load(a.ndfd_fit/name) for name in self.grid["models"]}
        self.signed = {**self.source.signed,
                       "adaptive_registration":file_hash(a.adaptive_registration),
                       "adaptive_code":file_hash(Path(__file__)),
                       "mos_frozen":file_hash(a.mos_fit/"frozen.json"),"grid_frozen":file_hash(a.ndfd_fit/"frozen.json"),
                       "analogue_frozen":file_hash(a.analogue_fit/"frozen.json"),
                       "analogue_code":file_hash(Path(day.__file__)),
                       "predecessor_exports":{m:file_hash(getattr(a,m+"_fit")/"test_predictions.csv.gz") for m in METHODS}}

    def build(self, split):
        mode = "score" if split=="val" else "export"
        history = self.source.inputs.upstream.history(["train","val"] if split=="val" else ["train","val","test"])
        meta, x, refs = self.source.build(split, mode, history,30)
        first, valid, issue = day.first_day(meta)
        grid = day.cube(self.source,self.meter,issue,30)
        np.testing.assert_array_equal(grid["start"].ravel(),valid.target_start_utc)
        station, _, station_x, station_refs = self.source.inputs.make(split,mode,history,6)
        np.testing.assert_array_equal(station.issue_utc,meta.issue_utc)
        np.testing.assert_array_equal(station.target_start_utc,meta.target_start_utc)
        airport = mos_model.incumbent(self.options.mos_fit,station_x,station_refs)
        grid_choices = ndfd_model.predictions(x,refs,self.ndfd_models)
        forecast = sum(w*grid_choices[k].to_numpy() for k,w in self.grid["weights"].items())
        base = refs.previous_coastal.to_numpy()
        shape = day.candidate_predictions(self.library,grid,base[first].reshape(-1,96))
        analogue = base.copy()
        analogue[first] = sum(w*shape[k].to_numpy() for k,w in self.analogues["weights"].items())
        original = np.column_stack([base, airport, forecast, analogue])
        if split=="test":
            for i, m in enumerate(METHODS):
                point_model.paired(getattr(self.options,m+"_fit")/"test_predictions.csv.gz",meta,original[:,i])
        # Every source forecast is known at the recorded issue, including all first-day forecast-only features.
        issued = pd.to_datetime(meta.issue_utc,unit="s",utc=True)
        for key, minutes in (("station_latest_cycle_utc",360),("coastal_00utc_cycle",240),("coastal_18utc_cycle",240),
                 ("hourly_radiation_cycle_utc",240),("bias_history_end_utc",0),("discussion_issued_utc",30),("ndfd_available_utc",30)):
            if (meta[key]+pd.Timedelta(minutes=minutes)>issued).any():
                raise ValueError(f"Upstream availability exceeded origin for {key}")
        selected = original[first].reshape(-1,96,len(METHODS))
        return meta, first, valid, original, profile_record(valid,issue,grid,selected)


def profile_record(meta, issue, grid, choices):
    meter = meta.truth.to_numpy().reshape(-1,96)
    sunny = grid["amplitude"] > .06
    observed = sunny & np.isfinite(meter)
    count = observed.sum(axis=1)
    end = np.max(np.where(observed,grid["start"]+900,-1),axis=1)
    err = np.where(observed[...,None],choices-meter[...,None],0.)*30
    losses = np.sum(err*err,axis=1)/np.maximum(count,1)[:,None]
    losses[count<20] = np.nan
    end[count<20] = -1
    hour = grid["hour"]
    features = []
    for start, stop in ((8,11),(11,14),(14,17)):
        valid = (hour>=start)&(hour<stop)
        baseline = choices[:,:,0]
        mean = lambda x: (x*valid[...,None]).sum(axis=1)/valid.sum(axis=1)[:,None]
        features.append(mean(np.concatenate([baseline[...,None],choices[:,:,1:]-baseline[...,None]],axis=2)))
    return {"issue":issue,"choices":choices,"end":end,"losses":losses,"feature":np.column_stack(features)}


def weights(ref, history, half_life, scale, similar):
    result = np.tile(PRIOR,(len(ref["issue"]),1))
    seen = np.full(len(ref["issue"]),-1,dtype=np.int64)
    past = np.zeros(len(ref["issue"]),dtype=np.int16)
    for i, issue in enumerate(ref["issue"]):
        age = (issue-history["end"])/86400
        eligible = (history["end"]>=0)&(age>=0)&(age<=60)&(history["issue"]<issue)
        if not eligible.any():
            continue
        rate = np.exp2(-age[eligible]/half_life)
        if similar:
            gap = (history["feature"][eligible]-ref["feature"][i])/np.tile([.20,.08,.08,.08],3)
            rate *= np.exp(-.5*(gap**2).mean(axis=1))
        if rate.sum()<.2:
            continue
        losses = rate@history["losses"][eligible]/rate.sum()
        moving = PRIOR*np.exp(-(losses-losses.min())/scale)
        result[i] = .25*PRIOR+.75*moving/moving.sum()
        seen[i] = history["end"][eligible].max()
        past[i] = eligible.sum()
    if np.any(seen>ref["issue"]):
        raise ValueError("Online weight used intervals ending after the issue")
    return result,seen,past


def candidate_profiles(ref, history):
    x = ref["choices"]
    estimates = {m:x[:,:,j].ravel() for j,m in enumerate(METHODS)}
    estimates["fixed_prior"] = (x@PRIOR).ravel()
    clocks = {}
    for span in (7,21):
        for temperature in (1.,4.):
            for similar in (False,True):
                label = f"{'similar_profiles' if similar else 'recent_error'}_{span}d_{temperature:g}"
                gain, last, count = weights(ref,history,span,temperature,similar)
                estimates[label] = np.einsum("dqm,dm->dq",x,gain).ravel()
                clocks[label] = (gain,last,count)
    return pd.DataFrame(estimates),clocks


def combined_history(previous, test):
    return {key:np.concatenate((previous[key],test[key])) for key in ("issue","end","losses","feature")}


def run(a):
    profiles=ForecastProfiles(a)
    path=a.output/"skippd_2019/d1"
    path.mkdir(parents=True,exist_ok=True)
    freeze,table=(path/name for name in ("frozen.json","validation_candidates.csv"))
    _,_,valid,_,history=profiles.build("val")
    site=profiles.source.inputs.site
    first_test=int(utc_seconds(site.time[windows(site,"d1","test","score")[0][:1]])[0])
    last_validation=valid.target_start_utc+900
    check=last_validation<=first_test
    if a.phase=="fit":
        if freeze.is_file():
            raise FileExistsError(freeze)
        forecasts,_=candidate_profiles(history,history)
        ranked=day.selections(valid[check],forecasts.loc[check].rename(columns={"coastal":"coastal_baseline"}))
        if not ranked:raise ValueError("No eligible validation predictions")
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in ranked]).to_csv(table,index=False)
        save_json(freeze,{**ranked[0],"inputs":profiles.signed,"models":{},"validation_sha256":file_hash(table),
                         "last_validation_interval_end_utc":int(last_validation[check].max()),
                         "validation_rows":int(check.sum())})
        print(ranked[0],flush=True)
        return
    saved=ndfd_model.saved(path)
    meta, first, test, original, now=profiles.build("test")
    if profiles.signed!=saved["inputs"] or saved["last_validation_interval_end_utc"]>now["issue"].min():
        raise ValueError("Forecast source or historical validation cutoff differs")
    estimates,clock=candidate_profiles(now,combined_history(history,now))
    estimates=estimates.rename(columns={"coastal":"coastal_baseline"})
    choice=saved["weights"]
    pred=original[:,0].copy()
    pred[first]=sum(w*estimates[key].to_numpy() for key,w in choice.items())
    last=np.full(len(now["issue"]),-1,dtype=np.int64)
    counts=np.zeros(len(now["issue"]),dtype=np.int16)
    for name in choice:
        if name in clock:
            last=np.maximum(last,clock[name][1])
            counts=np.maximum(counts,clock[name][2])
    stamps=np.full(len(meta),-1,dtype=np.int64)
    stamps[first]=np.repeat(last,96)
    meta["adaptive_scoring_history_end_utc"]=pd.to_datetime(stamps,unit="s",utc=True).where(stamps>=0)
    obs_days=np.isfinite(test.truth.to_numpy().reshape(-1,96)).any(axis=1)
    save_predictions(path/"test_predictions.csv.gz",meta,pred,site,"d1")
    scorer=Scoring(test)
    save_json(path/"test.json",{**scorer.metrics(pred[first]),"selection_sha256":file_hash(freeze)})
    checked=audit(a.output,a.data,"skippd",1,"d1")
    metrics=pd.concat([scorer.metrics(v,details=True).assign(method=k) for k,v in
                       [("selected",pred[first]),*((k,estimates[k]) for k in estimates)]])
    metrics.to_csv(path/"adaptive_monthly_comparison.csv",index=False)
    save_json(path/"adaptive_audit.json",{"all_predecessors_reproduced":True,"online_history_time_verified":True,
              "tested_origins":int(len(last)),"measured_origins_using_history":int((obs_days&(last>=0)).sum()),
              "maximum_completed_reference_days":int(counts.max())})
    print(checked,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance","discussions",
         "discussion-fit","discussion-registration","coastal","native-flux","coastal-fit","coastal-registration","ndfd",
         "registration","analogue-registration","mos-registration","mos-fit","ndfd-fit","analogue-fit","adaptive-registration","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--stage",dest="phase",choices=("fit","test"),required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        run(a)

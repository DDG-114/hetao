"""Hourly HRRR irradiance and causal same-clock bias correction on SKIPP'D D+1."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import flux_model, hourly_flux
from .audit import audit
from .data import DAY, load_sites
from .flux_model import FluxArchive, FluxInputs, incumbent
from .hourly_flux import HourlyFlux
from .run import Scoring, file_hash, fingerprint, model_prediction, save_json, save_predictions


def issued_forecast(spec, folder, regional, x, refs):
    out = np.zeros(len(x))
    for key,weight in spec["weights"].items():
        if key=="first_round":
            y = incumbent(regional,x,refs)
        elif key in refs:
            y = refs[key].to_numpy()
        else:
            y = model_prediction(joblib.load(folder/(key+".joblib")),x,refs)
        out += weight*np.asarray(y)
    return out


def local_slot(stamps):
    clock = pd.to_datetime(np.asarray(stamps),unit="s",utc=True).tz_convert("America/Los_Angeles")
    return np.asarray(clock.hour*4+clock.minute//15)


def past_bias(meta, clear, transmission, history):
    issue = meta.issue_utc.to_numpy()
    slot = local_slot(meta.target_start_utc)
    correction = np.zeros(len(meta))
    most_recent = np.full(len(meta),-1,dtype=np.int64)
    count = np.zeros(len(meta),dtype=np.int16)
    for quarter in np.unique(slot):
        dest = np.flatnonzero(slot==quarter)
        neighbour = (history.slot.to_numpy()-quarter+1)%96<=2
        old = history.loc[neighbour]
        if old.empty:
            continue
        ends = old.end_utc.to_numpy()
        stop = np.searchsorted(ends,issue[dest],side="right")
        # At most 3 matches per local day, plus the autumn clock change.
        index = stop[:,None]-np.arange(1,112)
        safe = np.maximum(0,index)
        age = (issue[dest,None]-ends[safe])/DAY
        valid = (index>=0)&(age>=0)&(age<=35)
        gap = np.abs(transmission[dest,None]-old.trans.to_numpy()[safe])
        similarity = np.where(np.isfinite(gap),np.exp(-gap/.20),.30)
        distance = np.where(old.slot.to_numpy()[safe]==quarter,1.,.45)
        w = valid*np.exp(-np.maximum(0,age)/10.)*similarity*distance
        total = w.sum(axis=1)
        enough = (valid.sum(axis=1)>=4)&(total>.25)&(clear[dest]>.045)
        ratios = (w*old.relative_error.to_numpy()[safe]).sum(axis=1)/np.maximum(total,1e-9)
        correction[dest] = np.where(enough,clear[dest]*np.clip(ratios,-.32,.32),0.)
        count[dest] = np.where(enough,valid.sum(axis=1),0)
        most_recent[dest] = np.where(enough,np.max(np.where(valid,ends[safe],-1),axis=1),-1)
    if np.any(most_recent>issue):
        raise ValueError("Future PV interval used by bias correction")
    return correction,most_recent,count


class ForecastInputs:
    def __init__(self,site,coarse,hourly,flux,regional):
        self.base = FluxInputs(site,coarse)
        self.hourly = hourly
        self.flux,self.regional = flux,regional
        self.spec = json.loads((flux/"frozen.json").read_text())

    def build(self,split,mode):
        meta,x,refs,old_cycle = self.base.build(split,mode)
        issued = issued_forecast(self.spec,self.flux,self.regional,x,refs)
        t = meta.target_start_utc.to_numpy()+450
        ix = meta.issue_utc.to_numpy()
        hourly,cycle = self.hourly.lookup(ix,t)
        clear = x.clear.to_numpy()
        ghi_clear = np.maximum(35.,1080.*np.maximum(x.sun_up.to_numpy(),0.)**1.12)
        ratio = np.clip(hourly[:,1]/ghi_clear,0.,1.3)
        tr = np.where(np.isfinite(ratio),ratio,x.wx_flux_ratio.to_numpy())
        sky = np.where(np.isfinite(x.slot_q80),x.slot_q80,clear)
        estimate = .5*(clear+sky)*ratio
        physical = np.where(np.isfinite(estimate),estimate,refs.flux_physics)
        refs["hourly_physics"] = np.clip(physical,-.02,1.1)
        refs["frozen_flux"] = issued
        for j,name in enumerate(("point","area","spatial_sd")):
            x["hourly_"+name] = hourly[:,j]
        x["hourly_flux_change"] = hourly[:,1]-x.wx_flux_area.to_numpy()
        x["hourly_flux_ratio"] = tr
        x["hourly_physics"] = refs.hourly_physics.to_numpy()
        meta["shortwave_cycle_utc"] = pd.to_datetime(old_cycle,unit="s",utc=True).where(old_cycle>=0)
        meta["hourly_radiation_cycle_utc"] = pd.to_datetime(cycle,unit="s",utc=True).where(cycle>=0)
        return meta,x,refs

    def history(self, splits):
        records = []
        for split in splits:
            meta,x,refs = self.build(split,"score")
            clear = x.clear.to_numpy()
            error = (meta.truth.to_numpy()-refs.frozen_flux.to_numpy())/np.maximum(clear,.06)
            ok = np.isfinite(error)&(clear>.045)
            target = meta.target_start_utc.to_numpy()
            records.append(pd.DataFrame({"slot":local_slot(target[ok]),"end_utc":target[ok]+900,
                "origin":meta.issue_utc.to_numpy()[ok],"relative_error":np.clip(error[ok],-.75,.75),
                "trans":x.hourly_flux_ratio.to_numpy()[ok]}))
        return (pd.concat(records).sort_values(["end_utc","origin"]).drop_duplicates("end_utc",keep="last")
                .reset_index(drop=True))

    def corrected(self,split,mode,history):
        meta,x,refs = self.build(split,mode)
        delta,latest,count = past_bias(meta,x.clear.to_numpy(),x.hourly_flux_ratio.to_numpy(),history)
        # A correction from recent production is strongest for the first day.
        delta *= np.exp(-np.maximum(0,meta.step.to_numpy()-96)/96.)
        for weight,key in ((.5,"bias_half"),(1.,"bias_full")):
            refs[key] = np.clip(refs.frozen_flux.to_numpy()+weight*delta,-.02,1.1)
        x["bias_at_issue"], x["matched_intervals"] = delta,count
        meta["bias_history_end_utc"] = pd.to_datetime(latest,unit="s",utc=True).where(latest>=0)
        meta["bias_history_count"] = count
        return meta,x,refs


def select(meta,pred):
    scorer = Scoring(meta)
    results = []
    def score(weights):
        y = sum(w*pred[k].to_numpy() for k,w in weights.items())
        by_month = scorer.metrics(y,details=True)
        metrics = scorer.metrics(y)
        label = " + ".join(f"{k} {w:g}" for k,w in weights.items())
        results.append({"candidate":label,"weights":weights,**metrics,
                        "worst_month_rmse":float(by_month.rmse_accuracy.min())})
    for k in pred:
        score({k:1.})
    for a,b in combinations(pred.columns,2):
        for w in (.25,.5,.75):
            score({a:w,b:1.-w})
    return sorted(results,key=lambda row:(-row["worst_month_rmse"],-row["rmse_accuracy"]))


def run(args):
    args.dataset = "skippd"
    base = fingerprint(args,1)
    prior = json.loads((args.incumbent/"frozen.json").read_text())
    coarse = json.loads((args.previous/"frozen.json").read_text())
    if (prior["fingerprints"]!=base or any(coarse["inputs"].get(k)!=v for k,v in base.items()) or
            coarse["inputs"]["frozen.json"]!=file_hash(args.incumbent/"frozen.json") or
            coarse["inputs"][args.flux.name]!=file_hash(args.flux) or
            coarse["inputs"]["flux_model.py"]!=file_hash(Path(flux_model.__file__))):
        raise ValueError("Original shortwave model chain differs")
    for path,hashes in ((args.incumbent,prior["model_digests"]),(args.previous,coarse["models"])):
        if any(file_hash(path/k)!=v for k,v in hashes.items()):
            raise ValueError("Frozen weights changed")
    site = load_sites(args.data,"skippd",weather_dir=args.weather,regional=args.regional)[0]
    inp = ForecastInputs(site,FluxArchive(args.flux),HourlyFlux(args.hourly),args.previous,args.incumbent)
    folder = args.output/"skippd_2019/d1"
    folder.mkdir(parents=True,exist_ok=True)
    frozen = folder/"frozen.json"
    signatures = {**base,"previous_flux":file_hash(args.previous/"frozen.json"),
                  "registration":file_hash(args.registration),"coarse_flux":file_hash(args.flux),
                  "hourly_flux":file_hash(args.hourly),"model_code":file_hash(Path(__file__)),
                  "hourly_archive_code":file_hash(Path(hourly_flux.__file__))}
    if args.phase=="fit":
        if frozen.exists():
            raise FileExistsError(frozen)
        history = inp.history(["train","val"])
        tr,x,refs = inp.corrected("train","train",history)
        vm,vx,vr = inp.corrected("val","score",history)
        pred = vr[["frozen_flux","hourly_physics","bias_half","bias_full"]].copy()
        models = {}
        for key,estimator in (
            ("hourly_tree",HistGradientBoostingRegressor(max_iter=210,max_leaf_nodes=18,
                 min_samples_leaf=32,max_bins=127,learning_rate=.05,l2_regularization=4,
                 early_stopping=False,random_state=114)),
            ("hourly_cat",CatBoostRegressor(iterations=390,depth=6,learning_rate=.055,
                 l2_leaf_reg=6,random_seed=114,allow_writing_files=False,verbose=False,thread_count=args.threads))):
            est = estimator.fit(x,tr.truth.to_numpy()-refs.hourly_physics.to_numpy(),
                                sample_weight=np.where(tr.step<=96,1.,.18))
            models[key] = {"regressor":est,"reference":"hourly_physics","columns":list(x.columns)}
            pred[key] = model_prediction(models[key],vx,vr)
        candidates = select(vm,pred)
        chosen = candidates[0]
        digests = {}
        for k in chosen["weights"]:
            if k in models:
                file = folder/(k+".joblib")
                joblib.dump(models[k],file,compress=2)
                digests[file.name] = file_hash(file)
        table = folder/"validation_candidates.csv"
        pd.DataFrame([{k:v for k,v in c.items() if k!="weights"} for c in candidates]).to_csv(table,index=False)
        save_json(frozen,{**chosen,"inputs":signatures,"models":digests,"candidates_sha256":file_hash(table)})
        print("validation",chosen,flush=True)
        return
    cfg = json.loads(frozen.read_text())
    if (cfg["inputs"]!=signatures or cfg["candidates_sha256"]!=file_hash(folder/"validation_candidates.csv")
            or any(file_hash(folder/k)!=v for k,v in cfg["models"].items())):
        raise ValueError("Forecast calibration or selection has changed")
    history = inp.history(["train","val","test"])
    meta,x,refs = inp.corrected("test","export",history)
    y = np.zeros(len(x))
    for k,w in cfg["weights"].items():
        values = refs[k] if k in refs else model_prediction(joblib.load(folder/(k+".joblib")),x,refs)
        y += w*np.asarray(values)
    old = pd.read_csv(args.previous/"test_predictions.csv.gz")
    if (len(old)!=len(meta) or not np.array_equal(pd.DatetimeIndex(pd.to_datetime(old.issue_utc,utc=True)).as_unit("s").asi8,
            meta.issue_utc.to_numpy()) or not np.array_equal(old.step,meta.step) or
            not np.allclose(old.prediction,refs.frozen_flux*site.capacity,atol=2e-5,rtol=0)):
        raise ValueError("Previously reported forecast could not be reproduced")
    valid = meta.step<=96
    score = Scoring(meta[valid]).metrics(y[valid])
    save_predictions(folder/"test_predictions.csv.gz",meta,y,site,"d1")
    save_json(folder/"test.json",{**score,"selection_sha256":file_hash(frozen)})
    audit(args.output,args.data,"skippd",1,"d1")
    frame = pd.read_csv(folder/"test_predictions.csv.gz")
    issue = pd.to_datetime(frame.issue_utc,utc=True)
    past = pd.to_datetime(frame.bias_history_end_utc,utc=True,format="mixed")
    wx = pd.to_datetime(frame.hourly_radiation_cycle_utc,utc=True,format="mixed")
    if ((past>issue).any() or (wx+pd.Timedelta(hours=4)>issue).any() or
        not np.array_equal(frame.bias_history_count>0,past.notna())):
        raise ValueError("Backdated historical bias or unreleased hourly irradiance")
    save_json(folder/"timing_audit.json",{"reproduced_original_forecast":True,"rows":len(frame),
        "historical_bias_rows":int(past.notna().sum()),"hourly_forecast_rows":int(wx.notna().sum()),
        "max_history_cutoff_lead_seconds":float((past-issue).dt.total_seconds().max())})
    print("test",score,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["fit","test"],required=True)
    for f in ("data","weather","regional","flux","hourly","incumbent","previous","registration","output"):
        p.add_argument("--"+f,required=True,type=Path)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

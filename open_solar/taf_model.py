"""Validation-frozen Stanford D+1 forecasts using the original issued Bay Area TAF bulletins."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import flux_model, hourly_flux, stanford_hourly, taf
from .audit import audit
from .data import load_sites
from .flux_model import FluxArchive
from .hourly_flux import HourlyFlux
from .run import Scoring, file_hash, fingerprint, model_prediction, save_json, save_predictions
from .stanford_hourly import ForecastInputs, select
from .taf import SITES, TerminalArchive


def frozen_forecast(folder, cfg, x, refs):
    y=np.zeros(len(x))
    for key,weight in cfg["weights"].items():
        vals=refs[key] if key in refs else model_prediction(joblib.load(folder/(key+".joblib")),x,refs)
        y+=weight*np.asarray(vals)
    return y


def mean_of(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.nanmean(np.column_stack(values),axis=1)


def ta_features(archive, issue, target, delay):
    fields, latest, end=archive.lookup(issue,target,delay)
    features={"taf_"+k:v for k,v in fields.items()}
    low=mean_of([fields[code+"_low"] for code in SITES])
    for name in ("cover","ceiling","wind_e","wind_n","temporary_low"):
        features["taf_bay_"+name]=mean_of([fields[c+"_"+name] for c in SITES])
    features["taf_bay_low"]=low
    features["taf_coast_inland"]=fields["KSFO_low"]-fields["KSJC_low"]
    # Evaluate other hours using the SAME previously transmitted bulletins. These columns never use the meter mask.
    days=pd.to_datetime(target,unit="s",utc=True).tz_convert("America/Los_Angeles").tz_localize(None).normalize()
    daysec=days.as_unit("s").asi8
    keys,inverse=np.unique(np.column_stack((issue,daysec)),axis=0,return_inverse=True)
    origins=keys[:,0]
    some=np.full(len(origins),-1,dtype=np.int64)
    times={}
    for h in (8,11,14,17):
        local=(pd.to_datetime(keys[:,1],unit="s")+pd.Timedelta(hours=h)).tz_localize("America/Los_Angeles")
        hourly,stamp,_=archive.lookup(origins,local.as_unit("s").asi8,delay)
        local_low=mean_of([hourly[c+"_low"] for c in SITES])
        features[f"taf_day_low_{h}"]=local_low[inverse]
        times[h]=local_low
        some=np.maximum(some,stamp)
    features["taf_day_clearing"]=(times[8]-times[14])[inverse]
    return features,latest,end,np.maximum(latest,some[inverse])


class Prepared:
    def __init__(self,args):
        site=load_sites(args.data,"skippd",weather_dir=args.weather,regional=args.regional)[0]
        self.site=site
        self.base=ForecastInputs(site,FluxArchive(args.flux),HourlyFlux(args.hourly),args.previous,args.incumbent)
        self.archive=TerminalArchive(args.terminal)
        self.prior=args.calibrated
        self.cfg=json.loads((self.prior/"frozen.json").read_text())

    def build(self,split,mode,history,delay):
        meta,x,refs=self.base.corrected(split,mode,history)
        old=frozen_forecast(self.prior,self.cfg,x,refs)
        ix=meta.issue_utc.to_numpy()
        target=meta.target_start_utc.to_numpy()+450
        features,target_stamp,valid_end,latest=ta_features(self.archive,ix,target,delay)
        low=features["taf_bay_low"]
        cover=features["taf_bay_cover"]
        tr=np.clip(1.-.59*np.nan_to_num(low)-.16*np.maximum(np.nan_to_num(cover)-np.nan_to_num(low),0.),.18,1.)
        clear=x.clear.to_numpy()
        physical=np.where(np.isfinite(low),clear*tr,old)
        nwp=np.clip(x.hourly_flux_ratio.to_numpy(),0.,1.25)
        diff=np.where(np.isfinite(low)&np.isfinite(nwp),clear*(tr-nwp),0.)
        features["taf_solar_difference"]=diff
        features["taf_sun_cloud"]=np.nan_to_num(low)*clear
        features["taf_sun_clearing"]=features["taf_day_clearing"]*clear
        features["taf_base"]=old
        features["taf_sun"]=clear
        refs["previous_hourly"]=old
        refs["taf_physical"]=np.clip(physical,-.02,1.1)
        refs["taf_adjust"]=np.clip(old+.35*diff,-.02,1.1)
        meta["taf_last_bulletin_utc"]=pd.to_datetime(latest,unit="s",utc=True).where(latest>=0)
        meta["taf_target_bulletin_utc"]=pd.to_datetime(target_stamp,unit="s",utc=True).where(target_stamp>=0)
        meta["taf_target_valid_until_utc"]=pd.to_datetime(valid_end,unit="s",utc=True).where(valid_end>=0)
        meta["taf_buffer_minutes"]=delay
        return meta,pd.concat([x,pd.DataFrame(features,index=x.index,dtype=np.float32)],axis=1),refs


def signed(args):
    args.dataset="skippd"
    base=fingerprint(args,1)
    prior=json.loads((args.incumbent/"frozen.json").read_text())
    coarse=json.loads((args.previous/"frozen.json").read_text())
    calibrated=json.loads((args.calibrated/"frozen.json").read_text())
    upstream={"previous_flux":file_hash(args.previous/"frozen.json"),"coarse_flux":file_hash(args.flux),
        "hourly_flux":file_hash(args.hourly),"model_code":file_hash(Path(stanford_hourly.__file__)),
        "hourly_archive_code":file_hash(Path(hourly_flux.__file__))}
    if (prior["fingerprints"]!=base or coarse["inputs"]["frozen.json"]!=file_hash(args.incumbent/"frozen.json") or
        coarse["inputs"]["flux_model.py"]!=file_hash(Path(flux_model.__file__)) or
        any(coarse["inputs"].get(k)!=v for k,v in base.items()) or
        any(calibrated["inputs"].get(k)!=v for k,v in {**base,**upstream}.items())):
        raise ValueError("Earlier Stanford predictor chain differs")
    for path,models in ((args.incumbent,prior["model_digests"]),(args.previous,coarse["models"]),
                         (args.calibrated,calibrated["models"])):
        if any(file_hash(path/k)!=v for k,v in models.items()):
            raise ValueError("Earlier frozen weights changed")
    return {**base,**upstream,"calibrated_freeze":file_hash(args.calibrated/"frozen.json"),
        "taf_manifest":file_hash(args.terminal/"source.json"),"registration":file_hash(args.registration),
        "taf_code":file_hash(Path(taf.__file__)),"method_code":file_hash(Path(__file__))}


def verify(folder,delay):
    f=pd.read_csv(folder/"test_predictions.csv.gz")
    convert=lambda col:pd.to_datetime(f[col],utc=True,format="mixed")
    issue,target=convert("issue_utc"),convert("target_start_utc")+pd.Timedelta(seconds=450)
    latest,direct,end=(convert(k) for k in ("taf_last_bulletin_utc","taf_target_bulletin_utc","taf_target_valid_until_utc"))
    if ((latest+pd.Timedelta(minutes=delay)>issue).any() or (direct>latest).any() or
        not direct.notna().equals(end.notna()) or (target>=end).any() or not f.taf_buffer_minutes.eq(delay).all() or
        (convert("bias_history_end_utc")>issue).any() or (convert("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>issue).any()):
        raise ValueError("TAF or historical calibration violated its issue-time limit")
    mask=f.scored & f.observed.notna()
    save_json(folder/"taf_audit.json",{"buffer_minutes":delay,"scored_meter_points":int(mask.sum()),
        "points_with_valid_target_taf":int((mask&direct.notna()).sum()),"previous_reproduced":True,
        "minimum_bulletin_age_minutes":float(((issue-latest).dt.total_seconds()/60).min())})


def run(args):
    signature=signed(args)
    inp=Prepared(args)
    out=args.output/"skippd_2019/d1"
    out.mkdir(parents=True,exist_ok=True)
    freeze=out/"frozen.json"
    if args.phase=="fit":
        if freeze.exists():
            raise FileExistsError(freeze)
        history=inp.base.history(["train","val"])
        tr,x,r=inp.build("train","train",history,20)
        vm,vx,vr=inp.build("val","score",history,20)
        pred=vr[["previous_hourly","taf_physical","taf_adjust"]].copy()
        models={}
        full=list(x.columns)
        small=[c for c in full if c.startswith("taf_") and (c.startswith("taf_bay_") or c.startswith("taf_sun") or
                c.startswith("taf_day_") or c in ("taf_solar_difference","taf_coast_inland"))]
        candidates=(("taf_ridge",small,"previous_hourly",
             make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),Ridge(alpha=900.))),
            ("taf_tree",full,"hourly_physics",HistGradientBoostingRegressor(max_iter=220,max_leaf_nodes=18,
              min_samples_leaf=35,learning_rate=.05,l2_regularization=5,max_bins=127,early_stopping=False,random_state=114)),
            ("taf_cat",full,"hourly_physics",CatBoostRegressor(iterations=430,depth=6,learning_rate=.055,
              l2_leaf_reg=7,random_seed=114,allow_writing_files=False,verbose=False,thread_count=args.threads)))
        for key,columns,ref,estimator in candidates:
            y=tr.truth.to_numpy()-r[ref].to_numpy()
            w=np.where(tr.step<=96,1.,.18)
            if key=="taf_ridge":
                estimator.fit(x[columns],y,ridge__sample_weight=w)
            else:
                estimator.fit(x[columns],y,sample_weight=w)
            models[key]={"regressor":estimator,"columns":columns,"reference":ref}
            pred[key]=model_prediction(models[key],vx,vr)
        results=select(vm,pred)
        chosen=results[0]
        hashes={}
        for key in chosen["weights"]:
            if key in models:
                f=out/(key+".joblib")
                joblib.dump(models[key],f,compress=2)
                hashes[f.name]=file_hash(f)
        table=out/"validation_candidates.csv"
        pd.DataFrame([{k:v for k,v in item.items() if k!="weights"} for item in results]).to_csv(table,index=False)
        save_json(freeze,{**chosen,"inputs":signature,"models":hashes,"validation_sha256":file_hash(table)})
        print("validation",chosen,flush=True)
        return
    best=json.loads(freeze.read_text())
    if (best["inputs"]!=signature or best["validation_sha256"]!=file_hash(out/"validation_candidates.csv")
        or any(file_hash(out/k)!=v for k,v in best["models"].items())):
        raise ValueError("Selection or input has changed")
    delay=20 if args.phase=="test" else 90
    hist=inp.base.history(["train","val","test"])
    meta,x,refs=inp.build("test","export",hist,delay)
    y=frozen_forecast(out,best,x,refs)
    old=pd.read_csv(args.calibrated/"test_predictions.csv.gz")
    if (not np.array_equal(pd.DatetimeIndex(pd.to_datetime(old.issue_utc,utc=True)).as_unit("s").asi8,
        meta.issue_utc.to_numpy()) or not np.array_equal(old.step,meta.step) or
        not np.allclose(old.prediction,refs.previous_hourly*inp.site.capacity,atol=2e-5,rtol=0)):
        raise ValueError("Earlier published forecasts differ")
    root=args.output if args.phase=="test" else args.output/"delay90"
    dest=root/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    valid=meta.step<=96
    score=Scoring(meta[valid]).metrics(y[valid])
    save_predictions(dest/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    save_json(dest/"test.json",{**score,"selection_sha256":file_hash(freeze)})
    audit(root,args.data,"skippd",1,"d1")
    verify(dest,delay)
    print("test",delay,score,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",required=True,choices=["fit","test","delay"])
    for f in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","terminal","registration","output"):
        p.add_argument("--"+f,required=True,type=Path)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

"""Validation-frozen GEFCom forecasts with genuinely earlier operational CFSv2 weather."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .audit import audit
from .data import DAY, load_sites, utc_seconds
from .features import Inputs, product, windows
from .official_month import replay_sites
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions


class RegionalForecast:
    def __init__(self,path):
        with np.load(path) as d:
            self.fields=d["weather"]
            self.cycles=d["cycle"]
            self.lat,self.lon=d["lat"],d["lon"]
            if list(d["leads"])!=[12,18,24,30,36] or list(d["names"])!=[
                    "solar_flux","clear_flux","cloud","low_cloud","temperature"]:
                raise ValueError("Unexpected archive fields or leads")
        if not np.all(np.diff(self.cycles)>0) or not np.all(self.cycles%DAY==12*3600):
            raise ValueError("Expected distinct, increasing midday cycles")

    def lookup(self,issue,midpoint,fields):
        day=midpoint//DAY*DAY
        cycle=day-12*3600
        row=np.searchsorted(self.cycles,cycle).clip(0,len(self.cycles)-1)
        phase=(midpoint-day)/(6*3600)
        a,b=np.floor(phase).astype(int),np.ceil(phase).astype(int)
        allowed=(self.cycles[row]==cycle)&(cycle+6*3600<=issue)
        frac=(phase-a).astype(np.float32)[:,None,None]
        left,right=fields[row,a],fields[row,b]
        data=left*(1-frac)+right*frac
        left_ratio=np.where(left[:,:,1]>30,left[:,:,0]/np.maximum(left[:,:,1],30.),np.nan)
        right_ratio=np.where(right[:,:,1]>30,right[:,:,0]/np.maximum(right[:,:,1],30.),np.nan)
        # At sunrise/sunset use the adjacent sunlit endpoint for atmospheric transmissivity.
        ratio=np.where(np.isfinite(left_ratio),np.where(np.isfinite(right_ratio),
                   left_ratio*(1-frac[:,:,0])+right_ratio*frac[:,:,0],left_ratio),right_ratio)
        cloud=1-.75*np.clip(data[:,:,2]/100.,0.,1.)**2.4
        ratio=np.where(np.isfinite(ratio),np.clip(ratio,0.,1.3),cloud)
        good=allowed & np.isfinite(data[:,:,2]).any(axis=1)
        return np.where(good[:,None,None],data,np.nan),np.where(good[:,None],ratio,np.nan),np.where(good,cycle,-1)

    def choose_cells(self,site):
        times=utc_seconds(site.time)
        ids=np.arange(0,site.cuts[0],3)
        ids=ids[(site.solar[ids,4]>.2)&np.isfinite(site.power[ids])]
        _,ratio,_=self.lookup(times[ids],times[ids]+site.step//2,self.fields)
        target=np.clip(site.power[ids]/site.solar[ids,4],0.,1.4)
        valid=np.isfinite(ratio)
        count=valid.sum(axis=0)
        mu=np.nansum(ratio,axis=0)/np.maximum(count,1)
        ymean=np.sum(np.where(valid,target[:,None],0.),axis=0)/np.maximum(count,1)
        x=np.where(valid,ratio-mu,0.)
        y=np.where(valid,target[:,None]-ymean,0.)
        scale=np.sqrt(np.sum(x*x,axis=0)*np.sum(y*y,axis=0))
        corr=np.divide(np.sum(x*y,axis=0),scale,out=np.full(len(count),-np.inf),where=(count>=100)&(scale>0))
        order=np.argsort(-corr,kind="stable")[:5]
        if not np.isfinite(corr[order]).all():
            raise ValueError("Insufficient historical weather for training-only grid selection")
        return order


class CFSInputs(Inputs):
    def __init__(self,site,peers,archive,indices):
        super().__init__(site,peers)
        self.archive=archive
        self.fields=np.take(archive.fields,indices,axis=2)

    def build(self,name,split,mode):
        meta,x,refs=super().build(name,split,mode)
        issue,target,_=windows(self.s,name,split,mode)
        data,ratio,cycles=self.archive.lookup(self.unix[issue],self.unix[target]+self.s.step//2,self.fields)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",category=RuntimeWarning)
            mean=np.nanmean(data,axis=1)
            trans=np.nanmean(ratio,axis=1)
            x["wx_cfs_ratio_sd"]=np.nanstd(ratio,axis=1)
        for j,k in enumerate(("flux","clear_flux","cloud","low_cloud","temperature")):
            x["wx_cfs_"+k]=mean[:,j]
            x["wx_cfs_central_"+k]=data[:,0,j]
        x["wx_cfs_ratio"]=trans
        x["wx_cfs_age"]=np.where(cycles>=0,(self.unix[issue]-cycles)/3600,np.nan)
        physical=self.clear[target]*trans
        refs["cfs_physics"]=np.clip(np.where(np.isfinite(physical),physical,refs.weather_physics),-.02,1.1)
        x["wx_cfs_physics"]=refs.cfs_physics.to_numpy()
        meta["cfs_cycle_utc"]=pd.to_datetime(cycles,unit="s",utc=True).where(cycles>=0)
        return meta,x.astype(np.float32),refs


def prior_prediction(path,x,refs):
    frozen=json.loads((path/"frozen.json").read_text())
    out=np.zeros(len(x))
    for key,w in frozen["weights"].items():
        vals=refs[key] if key in refs else model_prediction(joblib.load(path/(key+".joblib")),x,refs)
        out+=w*np.asarray(vals)
    return out


def task_run(job):
    args,task=job
    args.dataset="gefcom"
    official = args.phase=="june"
    solution = args.data/"gefcom2014_solar/Solar/Solution to Task 15/Solution to Task 15.csv"
    sites=replay_sites(args.data,solution) if official else load_sites(args.data,"gefcom",task)
    archive=RegionalForecast(args.archive)
    source=fingerprint(args,task)
    folder=args.output/f"gefcom_task_{task:02d}"
    original=args.prior/f"gefcom_task_{task:02d}"
    with threadpool_limits(limits=args.threads):
        for name in args.products.split(","):
            path=folder/name
            path.mkdir(parents=True,exist_ok=True)
            freeze=path/"frozen.json"
            before=original/name
            pri=json.loads((before/"frozen.json").read_text())
            if pri["fingerprints"]!=source or any(file_hash(before/k)!=v for k,v in pri["model_digests"].items()):
                raise ValueError("Prior regional model or code changed")
            signature={**source,**{p.name:file_hash(p) for p in (args.archive,args.registration,Path(__file__),before/"frozen.json")}}
            if args.phase=="fit":
                if freeze.exists():
                    existing=json.loads(freeze.read_text())
                    if existing["inputs"]!=signature or any(file_hash(path/k)!=v for k,v in existing["models"].items()):
                        raise ValueError("Incomplete or mismatched existing fit")
                    continue
                indices=[archive.choose_cells(s) for s in sites]
            else:
                best=json.loads(freeze.read_text())
                seal=json.loads((args.output/"selection.json").read_text())
                if seal[str(freeze.relative_to(args.output))]!=file_hash(freeze) or best["inputs"]!=signature:
                    raise ValueError("Frozen matrix or inputs changed")
                if any(file_hash(path/k)!=v for k,v in best["models"].items()):
                    raise ValueError("Frozen models changed")
                indices=[np.array(i,np.int64) for i in best["grid_indices"]]
            inputs=[CFSInputs(s,sites,archive,i) for s,i in zip(sites,indices)]
            if args.phase=="fit":
                train,x,refs=combine(inputs,name,"train","train")
                val,vx,vr=combine(inputs,name,"val","score")
                pred=vr[["cfs_physics"]].copy()
                pred["regional_first"]=prior_prediction(before,vx,vr)
                from catboost import CatBoostRegressor
                models={}
                for key,ref,est in (
                    ("cfs_tree","cfs_physics",HistGradientBoostingRegressor(max_iter=210,max_leaf_nodes=23,
                        min_samples_leaf=35,learning_rate=.06,l2_regularization=4,early_stopping=False,random_state=114)),
                    ("cfs_cat","smart_persistence" if name=="near" else "cfs_physics",
                        CatBoostRegressor(iterations=400,depth=7,learning_rate=.055,l2_leaf_reg=6,
                          thread_count=args.threads,random_seed=114,verbose=False,allow_writing_files=False))):
                    est.fit(x,train.truth.to_numpy()-refs[ref].to_numpy())
                    models[key]={"regressor":est,"reference":ref,"columns":list(x.columns)}
                    pred[key]=model_prediction(models[key],vx,vr)
                results=choose(pred,Scoring(val),name)
                chosen=results[0]
                hashes={}
                for k in chosen["weights"]:
                    if k in models:
                        f=path/(k+".joblib")
                        joblib.dump(models[k],f,compress=2)
                        hashes[f.name]=file_hash(f)
                pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in results]).to_csv(
                    path/"validation_candidates.csv",index=False)
                save_json(freeze,{**chosen,"inputs":signature,"models":hashes,"grid_indices":[i.tolist() for i in indices],
                    "grid_locations":[list(zip(archive.lat[i].astype(float),archive.lon[i].astype(float))) for i in indices]})
                print(task,name,"valid",chosen["candidate"],chosen["rmse_accuracy"],flush=True)
            else:
                meta,x,refs=combine(inputs,name,"test","export")
                pred=np.zeros(len(meta))
                for key,w in best["weights"].items():
                    if key=="regional_first":
                        vals=prior_prediction(before,x,refs)
                    elif key in refs:
                        vals=refs[key]
                    else:
                        vals=model_prediction(joblib.load(path/(key+".joblib")),x,refs)
                    pred+=w*np.asarray(vals)
                _,start,end=product(sites[0],name)
                mask=(meta.step>start)&(meta.step<=end)
                m=Scoring(meta[mask]).metrics(pred[mask])
                results_root=args.output/"official_june" if official else args.output
                dest=results_root/f"gefcom_task_{task:02d}"/name
                dest.mkdir(parents=True,exist_ok=True)
                save_predictions(dest/"test_predictions.csv.gz",meta,pred,sites[0],name)
                record={**m,"selection_sha256":file_hash(args.output/"selection.json")}
                if official:
                    record["solution_sha256"]=file_hash(solution)
                save_json(dest/"test.json",record)
                print(task,name,"raw check",audit(results_root,args.data,"gefcom",task,name,
                      truth_csv=solution if official else None),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["fit","seal","test","june"],required=True)
    for name in ("output","data","archive","prior","registration"):
        p.add_argument("--"+name,type=Path,required=name=="output")
    p.add_argument("--products",default="near,4h,d1")
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    if args.phase=="seal":
        dest=args.output/"selection.json"
        if dest.exists():
            raise FileExistsError(dest)
        matrix=[args.output/f"gefcom_task_{t:02d}"/h/"frozen.json"
                for t in range(1,16) for h in args.products.split(",")]
        save_json(dest,{str(f.relative_to(args.output)):file_hash(f) for f in matrix})
        return
    if not all((args.data,args.archive,args.prior,args.registration)):
        p.error("fit and test require data, archive, prior and registration")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks=[15] if args.phase=="june" else range(1,16)
        list(pool.map(task_run,[(args,t) for t in tasks]))


if __name__=="__main__":
    main()

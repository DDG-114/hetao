"""Test archived direct regional irradiance on the 2019 SKIPP'D day-ahead protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .audit import audit
from .data import DAY, load_sites
from .features import Inputs, windows
from .run import Scoring, choose, file_hash, fingerprint, model_prediction, save_json, save_predictions


class FluxArchive:
    def __init__(self,path):
        tab=pd.read_csv(path)
        if tab.duplicated(["cycle_utc","lead_h"]).any() or (tab.cycle_utc%DAY!=0).any():
            raise ValueError("Invalid daily operational cycles")
        if not tab.lead_h.isin(range(12,33,2)).all():
            raise ValueError("Unexpected shortwave forecast lead")
        self.cycles,row=np.unique(tab.cycle_utc.to_numpy(np.int64),return_inverse=True)
        self.data=np.full((len(self.cycles),11,3),np.nan)
        self.data[row,(tab.lead_h.to_numpy(int)-12)//2]=tab[["flux_point","flux_area_mean","flux_area_sd"]]

    def lookup(self,issue,target_mid):
        cycle=(issue-4*3600)//DAY*DAY
        row=np.searchsorted(self.cycles,cycle).clip(0,len(self.cycles)-1)
        phase=((target_mid-cycle)/3600-12)/2
        ok=(self.cycles[row]==cycle)&(phase>=0)&(phase<=10)
        nearest=np.clip(phase,0,10)
        a,b=np.floor(nearest).astype(int),np.ceil(nearest).astype(int)
        left,right=self.data[row,a],self.data[row,b]
        weight=(nearest-a)[:,None]
        vals=left*(1-weight)+right*weight
        ok&=np.isfinite(vals).all(axis=1)
        return np.where(ok[:,None],vals,np.nan),np.where(ok,cycle,-1)


class FluxInputs(Inputs):
    def __init__(self,site,archive):
        super().__init__(site)
        self.archive=archive

    def build(self,split,mode):
        meta,x,refs=super().build("d1",split,mode)
        issue,target,_=windows(self.s,"d1",split,mode)
        time=self.unix[target]+self.s.step//2
        vals,cycle=self.archive.lookup(self.unix[issue],time)
        for i,k in enumerate(("point","area","spatial_sd")):
            x["wx_flux_"+k]=vals[:,i]
        clear=self.clear[target]
        above=np.maximum(self.s.solar[target,2],0.)
        clearsky=1080*above**1.12
        ratio=np.clip(vals[:,1]/np.maximum(clearsky,35.),0.,1.3)
        x["wx_flux_ratio"]=ratio
        ref=np.where(np.isfinite(x.slot_q80),x.slot_q80,clear)
        fallback=refs.regional_cloud.to_numpy()
        physical=np.where(np.isfinite(ratio),.5*(ref+clear)*ratio,fallback)
        refs["flux_physics"]=np.clip(physical,-.02,1.1)
        days=(target-issue)//self.s.day+1
        prev=target-days*self.s.day
        past,_=self.archive.lookup(self.unix[issue]-days*DAY,time-days*DAY)
        previous_clear=np.maximum(self.s.solar[prev,2],0.)
        past_ratio=np.clip(past[:,1]/np.maximum(1080*previous_clear**1.12,35.),0.,1.3)
        adj=x.scaled_slot1.to_numpy()+ref*(ratio-past_ratio)
        refs["flux_change"]=np.clip(np.where(np.isfinite(adj),adj,physical),-.02,1.1)
        x["wx_flux_physics"],x["wx_flux_change"]=refs.flux_physics.to_numpy(),refs.flux_change.to_numpy()
        return meta,x.astype(np.float32),refs,cycle


def incumbent(folder,x,refs):
    frozen=json.loads((folder/"frozen.json").read_text())
    pred=np.zeros(len(x))
    for name,weight in frozen["weights"].items():
        source=refs[name] if name in refs else model_prediction(joblib.load(folder/(name+".joblib")),x,refs)
        pred+=weight*np.asarray(source)
    return pred


def run(args):
    args.dataset,args.coverage="skippd","calendar"
    main_signature=fingerprint(args,1)
    original=json.loads((args.incumbent/"frozen.json").read_text())
    if main_signature!=original["fingerprints"]:
        raise ValueError("Original data or original modelling code changed")
    for name,ref in original["model_digests"].items():
        if file_hash(args.incumbent/name)!=ref:
            raise ValueError("Original model changed")
    site=load_sites(args.data,"skippd",weather_dir=args.weather,regional=args.regional)[0]
    inputs=FluxInputs(site,FluxArchive(args.flux))
    out=args.output/"skippd_2019/d1"
    out.mkdir(parents=True,exist_ok=True)
    signed={**main_signature,**{f.name:file_hash(f) for f in
            (Path(__file__),args.flux,args.registration,args.incumbent/"frozen.json")}}
    sealed=out/"frozen.json"
    if args.phase=="fit":
        if sealed.exists():
            raise FileExistsError(sealed)
        meta,x,refs,_=inputs.build("train","train")
        vm,vx,vr,_=inputs.build("val","score")
        pred=vr[["flux_physics","flux_change"]].copy()
        pred["first_round"]=incumbent(args.incumbent,vx,vr)
        models={}
        from catboost import CatBoostRegressor
        for name,ref,est in (
            ("flux_tree","flux_physics",HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=18,
                  min_samples_leaf=36,learning_rate=.055,l2_regularization=4,early_stopping=False,random_state=114)),
            ("flux_cat","flux_physics",CatBoostRegressor(iterations=420,depth=6,learning_rate=.055,
                  l2_leaf_reg=6,random_seed=114,verbose=False,allow_writing_files=False,thread_count=args.threads)),
            ("flux_correct","flux_change",CatBoostRegressor(iterations=350,depth=7,learning_rate=.055,
                  l2_leaf_reg=6,random_seed=114,verbose=False,allow_writing_files=False,thread_count=args.threads))):
            est.fit(x,meta.truth.to_numpy()-refs[ref].to_numpy())
            models[name]={"regressor":est,"reference":ref,"columns":list(x.columns)}
            pred[name]=model_prediction(models[name],vx,vr)
        result=choose(pred,Scoring(vm),"d1")
        best=result[0]
        hashes={}
        for k in best["weights"]:
            if k in models:
                p=out/(k+".joblib")
                joblib.dump(models[k],p,compress=2)
                hashes[p.name]=file_hash(p)
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in result]).to_csv(
                   out/"validation_candidates.csv",index=False)
        save_json(sealed,{**best,"inputs":signed,"models":hashes})
        print("validation",best,flush=True)
        return
    chosen=json.loads(sealed.read_text())
    if chosen["inputs"]!=signed or any(file_hash(out/k)!=v for k,v in chosen["models"].items()):
        raise ValueError("Frozen records differ")
    meta,x,refs,cycle=inputs.build("test","export")
    pred=np.zeros(len(meta))
    for name,w in chosen["weights"].items():
        if name=="first_round":
            vals=incumbent(args.incumbent,x,refs)
        elif name in refs:
            vals=refs[name]
        else:
            vals=model_prediction(joblib.load(out/(name+".joblib")),x,refs)
        pred+=w*np.asarray(vals)
    meta["shortwave_cycle_utc"]=pd.to_datetime(cycle,unit="s",utc=True).where(cycle>=0)
    score_rows=meta.step<=96
    score=Scoring(meta[score_rows]).metrics(pred[score_rows])
    save_predictions(out/"test_predictions.csv.gz",meta,pred,site,"d1")
    save_json(out/"test.json",{**score,"selection_sha256":file_hash(sealed)})
    print("raw check",audit(args.output,args.data,"skippd",1,"d1"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weather","regional","flux","registration","incumbent","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",choices=["fit","test"],required=True)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

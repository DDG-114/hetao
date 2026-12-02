"""Backtest regional low clouds, boundary-layer depth and shortwave forecasts for the Stanford roof."""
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
from threadpoolctl import threadpool_limits

from . import cloud_bounds, coastal_flux, coastal_weather, discussion, discussion_model, mos_model, point_model
from .audit import audit
from .data import utc_seconds
from .run import Scoring, file_hash, save_json, save_predictions
from .stanford_hourly import select


def fields(archive,issue,start,roof,delay):
    target=start+450
    now,ncycle=archive.lookup(issue,target,0,delay)
    old,ocycle=archive.lookup(issue,target,18,delay)
    combined=np.where(np.isfinite(now),now,old)
    names=list(coastal_weather.VARIABLES)
    idx={n:names.index(n) for n in names}
    x={}
    for j,site in enumerate(coastal_weather.SITES):
        for k,var in enumerate(names):
            x[f"{site}_{var}"]=combined[:,j,k,1]
        if j in (0,1,2,3):
            for var in ("flux","low","pbl"):
                x[f"{site}_{var}_revision"]=now[:,j,idx[var],1]-old[:,j,idx[var],1]
    for key in ("solar_east","solar_north","solar_up","roof_amplitude"):
        x[key]=roof[key].to_numpy()
    up=np.maximum(x["solar_up"],.04)
    flux=combined[:,:,idx["flux"],1]
    cloud=combined[:,:,idx["low"],1]/100.
    # Give most weight to the roof and separate the nearby coast, foothills and bay sites.
    weights=np.array([.50,.10,.15,.15,.05,.03,.02])
    valid=np.isfinite(flux)
    den=valid@weights
    smooth=np.divide(np.nansum(flux*weights,axis=1),den,out=np.full(len(up),np.nan),where=den>0)
    x["spatial_flux"]=smooth
    x["coast_cloud_gradient"]=cloud[:,1]-cloud[:,0]
    x["foothill_cloud_gradient"]=cloud[:,2]-cloud[:,0]
    x["bay_cloud_gradient"]=cloud[:,4]-cloud[:,3]
    x["coast_ceiling_relative"]=combined[:,1,idx["ceiling"],1]-combined[:,0,idx["pbl"],1]
    x["roof_cloud_thickness_proxy"]=combined[:,0,idx["pbl"],1]-combined[:,0,idx["ceiling"],1]
    x["roof_minus_region_flux"]=flux[:,0]-smooth
    x["cloud_dispersal"]=x["coast_cloud_gradient"]*combined[:,0,idx["wind_u"],1]
    transmission=np.clip(smooth/(1020.*up),0.,1.25)
    x["coastal_transmission"]=transmission
    physical=np.where(np.isfinite(transmission),x["roof_amplitude"]*transmission,roof.physics.to_numpy())
    x["coastal_physics"]=np.clip(physical,-.02,1.1)
    x["both_operations_present"]=(ncycle>=0)&(ocycle>=0)
    return pd.DataFrame(x,index=roof.index,dtype=np.float32),ncycle,ocycle


def make(a,inp,coast,afd,discussion_fit,split,mode,history,delay):
    meta,wx,combined,refs=inp.make(split,mode,history,6)
    x,now,old=fields(coast,meta.issue_utc.to_numpy(),meta.target_start_utc.to_numpy(),wx,delay)
    prior,stamp=point_model.discussion_forecast(a,discussion_fit,afd,meta,wx,refs)
    x["prior_shortwave"]=combined.prior_hourly_flux_ratio.to_numpy()
    x["prior_power"]=refs.previous_hourly.to_numpy()
    refs["previous_discussion"]=prior
    for key,val in (("coastal_00utc_cycle",now),("coastal_18utc_cycle",old),("discussion_issued_utc",stamp)):
        meta[key]=pd.to_datetime(val,unit="s",utc=True).where(val>=0)
    meta["coastal_shortwave_available"]=np.isfinite(x.spatial_flux)
    return meta,x,refs


def predictions(x,refs,models):
    hourly=refs.previous_hourly.to_numpy()
    available=x.roof_low.notna()|x.spatial_flux.notna()
    ratio=x.coastal_transmission.to_numpy()-x.prior_shortwave.to_numpy()
    corrected=np.clip(hourly+.55*x.roof_amplitude.to_numpy()*ratio,-.02,1.1)
    pred=pd.DataFrame({"previous_hourly":hourly,"previous_discussion":refs.previous_discussion,
        "regional_radiation":np.where(np.isfinite(corrected),corrected,hourly)})
    for key,model in models.items():
        original=x.coastal_physics.to_numpy() if model["direct"] else hourly
        estimate=original+model["regressor"].predict(x[model["columns"]])
        pred[key]=np.where(available,np.clip(estimate,-.02,1.1),hourly)
    return pred


def run(a):
    signed=mos_model.signature(a)
    old=json.loads((a.discussion_fit/"frozen.json").read_text())
    signed_discussion={**signed,"registration":file_hash(a.discussion_registration),
        "discussion_code":file_hash(Path(discussion.__file__)),"model_code_discussion":file_hash(Path(discussion_model.__file__)),
        "meter_clock_code":file_hash(Path(cloud_bounds.__file__)),"bulletins":file_hash(a.discussions/"bulletins.json"),
        "bulletin_inventory":file_hash(a.discussions/"source.json")}
    if (old["inputs"]!=signed_discussion or old["validation_sha256"]!=file_hash(a.discussion_fit/"validation_candidates.csv")
            or any(file_hash(a.discussion_fit/k)!=v for k,v in old["models"].items())):
        raise ValueError("Previous discussion model no longer matches its original data and weights")
    signed.update(discussion_fit=file_hash(a.discussion_fit/"frozen.json"),coastal=file_hash(a.coastal/"stanford_coastal.npz"),
        coastal_source=file_hash(a.coastal/"source.json"),flux_source=file_hash(a.native_flux/"source.json"),
        native_flux=file_hash(a.native_flux/"stanford_coastal_flux.npz"),coastal_reader=file_hash(Path(coastal_weather.__file__)),
        shortwave_reader=file_hash(Path(coastal_flux.__file__)),point_functions=file_hash(Path(point_model.__file__)),
        model=file_hash(Path(__file__)))
    inp,coast=mos_model.Inputs(a),coastal_weather.CoastalArchive(a.coastal)
    coastal_flux.attach(coast,a.native_flux)
    args=(a,inp,coast,discussion.Discussions(a.discussions),old)
    folder=a.output/"skippd_2019/d1"
    folder.mkdir(parents=True,exist_ok=True)
    freeze,table=folder/"frozen.json",folder/"validation_candidates.csv"
    if a.phase=="fit":
        if freeze.is_file():raise FileExistsError(freeze)
        history=inp.upstream.history(["train","val"])
        tr,x,refs=make(*args,"train","train",history,4)
        vm,vx,vr=make(*args,"val","score",history,4)
        hist,power,when=cloud_bounds.historical(inp.archive,a.data)
        _,unique=np.unique(when,return_index=True)
        unique=unique[when[unique]>=coast.cycles.min()+86400]
        hist=hist.iloc[unique].reset_index(drop=True);power=power[unique];when=when[unique]
        origins=utc_seconds(pd.to_datetime(when,unit="s",utc=True).tz_convert(mos_model.TZ).normalize())-900
        hx,_,_=fields(coast,origins,when,hist,4)
        columns=list(hx.columns)
        first=tr.step<=96
        both=pd.concat([hx,x.loc[first,columns]],ignore_index=True)
        y=np.r_[power,tr.loc[first,"truth"]]
        have=both.roof_low.notna()|both.spatial_flux.notna()
        older=CatBoostRegressor(iterations=520,depth=7,learning_rate=.05,l2_leaf_reg=9.,random_seed=114,
            thread_count=a.threads,verbose=False,allow_writing_files=False)
        older.fit(both.loc[have,columns],y[have]-both.loc[have,"coastal_physics"].to_numpy())
        recent=first&(x.roof_low.notna()|x.spatial_flux.notna())
        local=HistGradientBoostingRegressor(max_iter=175,max_leaf_nodes=13,min_samples_leaf=45,max_bins=127,
            learning_rate=.045,l2_regularization=9.,early_stopping=False,random_state=114)
        local.fit(x.loc[recent],tr.loc[recent,"truth"].to_numpy()-refs.loc[recent,"previous_hourly"].to_numpy())
        models={"coastal_direct":{"regressor":older,"columns":columns,"direct":True},
                "coastal_residual":{"regressor":local,"columns":list(x),"direct":False}}
        ranked=select(vm,predictions(vx,vr,models))
        chosen,hashes=ranked[0],{}
        for key in chosen["weights"]:
            if key in models:
                path=folder/(key+".joblib")
                joblib.dump(models[key],path,compress=2)
                hashes[path.name]=file_hash(path)
        pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in ranked]).to_csv(table,index=False)
        latest=int(max(when.max(),tr.loc[recent,"target_start_utc"].max())+900)
        if latest>vm.issue_utc.min():raise ValueError("Training uses later meter observations")
        save_json(freeze,{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table),
            "training_last_interval_end_utc":latest,"multiyear_quarters":int(have.sum()),"recent_quarters":int(recent.sum())})
        print(chosen,flush=True)
        return
    cfg=json.loads(freeze.read_text())
    if (cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(table) or
            any(file_hash(folder/k)!=v for k,v in cfg["models"].items())):raise ValueError("Changed validation selection")
    delay=6 if a.phase=="delay" else 4
    meta,x,refs=make(*args,"test","export",inp.upstream.history(["train","val","test"]),delay)
    point_model.paired(a.calibrated/"test_predictions.csv.gz",meta,refs.previous_hourly.to_numpy())
    point_model.paired(a.discussion_fit/"test_predictions.csv.gz",meta,refs.previous_discussion.to_numpy())
    models={k[:-7]:joblib.load(folder/k) for k in cfg["models"]}
    candidates=predictions(x,refs,models)
    pred=sum(w*candidates[k].to_numpy() for k,w in cfg["weights"].items())
    root=a.output/("delay6" if a.phase=="delay" else "")
    dest=root/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    save_predictions(dest/"test_predictions.csv.gz",meta,pred,inp.site,"d1")
    first=meta.step<=96
    save_json(dest/"test.json",{**Scoring(meta[first]).metrics(pred[first]),"selection_sha256":file_hash(freeze)})
    checked=audit(root,a.data,"skippd",1,"d1")
    df=pd.read_csv(dest/"test_predictions.csv.gz")
    clock=lambda key:pd.to_datetime(df[key],format="mixed",utc=True)
    issue=clock("issue_utc")
    ages=[]
    for key,hour in (("coastal_00utc_cycle",0),("coastal_18utc_cycle",18)):
        cycle=clock(key)
        age=(issue-cycle).dt.total_seconds()/3600.
        if (age<delay).any() or not cycle.dropna().dt.hour.eq(hour).all():raise ValueError("Invalid regional operational vintage")
        if age.notna().any():ages.append(float(age.min()))
    if ((clock("discussion_issued_utc")+pd.Timedelta(minutes=30)>issue).any() or
            (clock("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>issue).any() or
            (clock("station_latest_cycle_utc")+pd.Timedelta(hours=6)>issue).any() or (clock("bias_history_end_utc")>issue).any()
            or cfg["training_last_interval_end_utc"]>meta.issue_utc.min()):
        raise ValueError("Upstream source crosses forecast deadline")
    use=df.scored&df.observed.notna()
    save_json(dest/"coastal_audit.json",{"previous_reproduced":True,"discussion_reproduced":True,"delay_hours":delay,
        "minimum_weather_age_hours":min(ages),"scored_quarters":int(use.sum()),
        "with_region":int((use&(clock("coastal_00utc_cycle").notna()|clock("coastal_18utc_cycle").notna())).sum()),
        "with_regional_shortwave":int((use&df.coastal_shortwave_available).sum())})
    print(a.phase,checked,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance","discussions","discussion-fit",
              "discussion-registration","coastal","native-flux","registration","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","test","delay"),required=True)
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        run(a)

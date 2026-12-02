"""Use weather discussions issued the previous evening to estimate daylight power residuals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from . import cloud_bounds, discussion, mos_model
from .audit import audit
from .data import utc_seconds
from .discussion import Discussions
from .mos_model import Inputs,TZ
from .run import Scoring,file_hash,save_json,save_predictions
from .stanford_hourly import select


def weather(x,start):
    local=pd.to_datetime(start,unit="s",utc=True).tz_convert(TZ)
    b=np.digitize(local.hour,[8,10,12,14,16])
    cols=["mos_cover","NAM_cover","GFS_cover","forecast_cloud_spread","NAM_low_ceiling",
          "GFS_low_ceiling","NAM_pop6","GFS_pop6","day_8_mos_cover","day_12_mos_cover","day_16_mos_cover"]
    values=x[cols].copy().fillna(-.25).reset_index(drop=True)
    values["sun"]=x.solar_up.to_numpy()
    values["azimuth_east"]=x.solar_east.to_numpy()
    values["transmission"]=x.sky_transmission.to_numpy()
    return b,values


def training(x,truth,base,issue,target):
    bins,wx=weather(x,target)
    amp=x.roof_amplitude.to_numpy()
    use=(amp>.07)&np.isfinite(truth)&np.isfinite(base)
    combined=wx.assign(origin=issue,period=bins,ratio=np.clip((truth-base)/np.maximum(amp,.08),-1.4,1.4))
    return combined[use].groupby(["origin","period"],as_index=False).mean()


def matrix(text,w,vec):
    words=vec.transform(text)
    return sparse.hstack((words,sparse.csr_matrix(w.to_numpy(np.float64))),format="csr")


def models(afd,rows,regularization):
    origins=np.unique(rows.origin)
    docs,_=afd.at(origins,30)
    vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=4,max_df=.97,
                        max_features=4000,stop_words="english",strip_accents="ascii")
    vec.fit(docs)
    cols=[c for c in rows if c not in ("origin","period","ratio")]
    fitted={}
    for b,part in rows.groupby("period"):
        text,stamp=afd.at(part.origin.to_numpy(),30)
        ok=stamp>=0
        if ok.sum()<20: raise ValueError("Too few issued discussions for daylight training")
        design=matrix(text[ok],part.loc[ok,cols],vec)
        fit=Ridge(alpha=regularization,solver="lsqr",tol=1e-7)
        fit.fit(design,part.loc[ok,"ratio"])
        fitted[int(b)]=fit
    return {"vectorizer":vec,"columns":cols,"regressors":fitted}


def estimate(coef,text,stamps,issue,start,x,base,previous):
    bins,wx=weather(x,start)
    amp=x.roof_amplitude.to_numpy()
    valid=(amp>.07)&(stamps>=0)
    result=previous.copy()
    # One prediction per origin and daylight period, using only weather forecasts for that target day.
    day=pd.to_datetime(start,unit="s",utc=True).tz_convert(TZ).tz_localize(None).normalize().as_unit("s").asi8
    batch=wx.assign(origin=issue,period=bins,day=day)
    if not valid.any(): return result
    aggregated=batch.loc[valid].groupby(["origin","period","day"],as_index=False).mean()
    idx=pd.MultiIndex.from_frame(aggregated[["origin","period","day"]])
    row=idx.get_indexer(pd.MultiIndex.from_frame(batch.loc[valid,["origin","period","day"]]))
    rev=pd.Series(text,index=issue).groupby(level=0).first()
    ratio=np.zeros(len(aggregated))
    for b,subset in aggregated.groupby("period"):
        design=matrix(rev.reindex(subset.origin).to_numpy(),subset[coef["columns"]],coef["vectorizer"])
        ratio[subset.index]=coef["regressors"][int(b)].predict(design)
    direct=base[valid]+amp[valid]*np.clip(ratio[row],-.8,.8)
    weight=np.exp(-np.maximum(0.,(start[valid]-issue[valid])/86400.-1.))
    result[valid]=(1-weight)*previous[valid]+weight*direct
    return np.clip(result,-.02,1.1)


def run(a):
    signed=mos_model.signature(a)
    signed.update(discussion_code=file_hash(Path(discussion.__file__)),model_code_discussion=file_hash(Path(__file__)),
        meter_clock_code=file_hash(Path(cloud_bounds.__file__)),bulletins=file_hash(a.discussions/"bulletins.json"),
        bulletin_inventory=file_hash(a.discussions/"source.json"))
    af=Discussions(a.discussions)
    inp=Inputs(a)
    dest=a.output/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    freeze,table=dest/"frozen.json",dest/"validation_candidates.csv"
    if a.phase=="fit":
        if freeze.exists(): raise FileExistsError(freeze)
        history=inp.upstream.history(["train","val"])
        tr,tx,_,trr=inp.make("train","train",history,6)
        vm,vx,_,vr=inp.make("val","score",history,6)
        one=(tr.step<=96).to_numpy()
        oldx,oldy,ts=cloud_bounds.historical(inp.archive,a.data)
        historic_clock=pd.to_datetime(ts,unit="s",utc=True).tz_convert(TZ)
        old_issue=utc_seconds(historic_clock.normalize())-900
        earlier=training(oldx,oldy,oldx.physics.to_numpy(),old_issue,ts)
        origin,tstart=tr.issue_utc.to_numpy()[one],tr.target_start_utc.to_numpy()[one]
        currentx=tx.loc[one].reset_index(drop=True)
        real=tr.truth.to_numpy()[one]
        direct=training(currentx,real,trr.station_physics.to_numpy()[one],origin,tstart)
        residual=training(currentx,real,trr.previous_hourly.to_numpy()[one],origin,tstart)
        both=pd.concat([earlier,direct],ignore_index=True)
        vi,vt=vm.issue_utc.to_numpy(),vm.target_start_utc.to_numpy()
        text,stamp=af.at(vi,30)
        val=pd.DataFrame({"previous_hourly":vr.previous_hourly})
        fit={}
        for key,data,alpha,ref in (("text_direct_10",both,10.,"station_physics"),("text_direct_40",both,40.,"station_physics"),
                                   ("text_residual_8",residual,8.,"previous_hourly"),("text_residual_30",residual,30.,"previous_hourly")):
            coef=models(af,data,alpha)
            fit[key]=(coef,ref)
            val[key]=estimate(coef,text,stamp,vi,vt,vx,vr[ref].to_numpy(),vr.previous_hourly.to_numpy())
        comparison=select(vm,val)
        chosen=comparison[0]
        hashes={}
        for k in chosen["weights"]:
            if k in fit:
                p=dest/(k+".joblib")
                joblib.dump(fit[k],p,compress=2)
                hashes[p.name]=file_hash(p)
        pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in comparison]).to_csv(table,index=False)
        save_json(freeze,{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table),
            "historical_training_days":int(earlier.origin.nunique()),"recent_training_days":int(residual.origin.nunique()),
            "last_training_target_end_utc":int(max(ts.max(),tstart.max())+900)})
        print("validation",chosen,flush=True)
        return
    cfg=json.loads(freeze.read_text())
    if (signed!=cfg["inputs"] or file_hash(table)!=cfg["validation_sha256"] or
            any(file_hash(dest/k)!=v for k,v in cfg["models"].items())):
        raise ValueError("Discussion predictors or training changed")
    delay=120 if a.phase=="delay" else 30
    meta,x,_,refs=inp.make("test","export",inp.upstream.history(["train","val","test"]),6)
    issue,target=meta.issue_utc.to_numpy(),meta.target_start_utc.to_numpy()
    text,stamps=af.at(issue,delay)
    previous=refs.previous_hourly.to_numpy()
    truth=pd.read_csv(a.calibrated/"test_predictions.csv.gz")
    for k in ("issue_utc","target_start_utc"):
        np.testing.assert_equal(utc_seconds(pd.to_datetime(truth[k],format="mixed",utc=True)),meta[k].to_numpy())
    np.testing.assert_equal(truth.step.to_numpy(),meta.step.to_numpy())
    np.testing.assert_allclose(truth.prediction,previous*30.,atol=2e-5,rtol=0)
    y=np.zeros(len(meta))
    for k,w in cfg["weights"].items():
        if k=="previous_hourly":
            y+=w*previous
        else:
            coef,ref=joblib.load(dest/(k+".joblib"))
            y+=w*estimate(coef,text,stamps,issue,target,x,refs[ref].to_numpy(),previous)
    meta["discussion_issued_utc"]=pd.to_datetime(stamps,unit="s",utc=True).where(stamps>=0)
    root=a.output/"delay120" if a.phase=="delay" else a.output
    folder=root/"skippd_2019/d1"
    folder.mkdir(parents=True,exist_ok=True)
    first=meta.step<=96
    save_predictions(folder/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    save_json(folder/"test.json",{**Scoring(meta[first]).metrics(y[first]),"selection_sha256":file_hash(freeze)})
    checked=audit(root,a.data,"skippd",1,"d1")
    df=pd.read_csv(folder/"test_predictions.csv.gz")
    stamp=lambda k:pd.to_datetime(df[k],format="mixed",utc=True)
    ix=stamp("issue_utc")
    age=(ix-stamp("discussion_issued_utc")).dt.total_seconds()/60.
    if ((age<delay).any() or (age>1440).any() or (stamp("station_latest_cycle_utc")+pd.Timedelta(hours=6)>ix).any()
            or (stamp("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>ix).any() or (stamp("bias_history_end_utc")>ix).any()
            or cfg["last_training_target_end_utc"]>issue.min()):
        raise ValueError("Day-ahead input clock exceeded issue")
    active=df.scored&df.observed.notna()
    save_json(folder/"discussion_audit.json",{"previous_reproduced":True,"delay_minutes":delay,
        "min_bulletin_age_minutes":float(age.min()),"scored_with_valid_discussion":int((active&age.notna()).sum()),
        "scored_quarters":int(active.sum()),"distinct_forecast_issues":int(ix.nunique())})
    print("test",delay,checked,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance","discussions","registration","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",required=True,choices=("fit","test","delay"))
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        run(a)

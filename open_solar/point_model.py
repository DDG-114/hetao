"""Evaluate the Bay Area forecaster's point-specific cloud predictions on the Stanford meter."""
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

from . import cloud_bounds, discussion, discussion_model, mos_model, point_matrix
from .audit import audit
from .data import utc_seconds
from .mos_model import TZ
from .run import Scoring, file_hash, save_json, save_predictions
from .stanford_hourly import select


def feature_frame(archive,issue,target,weather,delay):
    center = target+450
    fields,direct = archive.lookup(issue,center,delay)
    stamps = direct.copy()
    frame = {}
    for n,site in enumerate(("moffett","sanjose","sanfrancisco")):
        for k,key in enumerate(point_matrix.FIELDS):
            frame[f"point_{site}_{key}"] = fields[:,n,k]
    cover = fields[:,:,0]
    weight = np.array([.65,.22,.13])
    denom = np.isfinite(cover)@weight
    avg = np.divide(np.nansum(cover*weight,axis=1),denom,out=np.full(len(cover),np.nan),where=denom>0)
    frame["point_cloud"] = avg
    frame["point_bay_gradient"] = cover[:,2]-cover[:,0]
    frame["point_inland_gradient"] = cover[:,1]-cover[:,0]
    frame["point_dewpoint_depression"] = fields[:,0,1]-fields[:,0,2]
    for h in (-3,3):
        other,stamp = archive.lookup(issue,center+h*3600,delay)
        stamps = np.maximum(stamps,stamp)
        frame[f"point_moffett_change_{h}"] = other[:,0,0]-cover[:,0]
    local = pd.to_datetime(target,unit="s",utc=True).tz_convert(TZ)
    day = local.tz_localize(None).normalize().as_unit("s").asi8
    pairs,take = np.unique(np.column_stack((issue,day)),axis=0,return_inverse=True)
    for hour in (8,12,16):
        at = (pd.to_datetime(pairs[:,1],unit="s")+pd.Timedelta(hours=hour)).tz_localize(TZ)
        ahead,stamp = archive.lookup(pairs[:,0],utc_seconds(at),delay)
        stamps = np.maximum(stamps,stamp[take])
        frame[f"point_{hour}_moffett"] = ahead[take,0,0]
        frame[f"point_{hour}_bay"] = ahead[take,2,0]
    frame["point_transmission"] = 1.-.77*np.clip(avg,0,1)**2.15
    frame["point_physics"] = np.where(np.isfinite(avg),weather.roof_amplitude.to_numpy()*frame["point_transmission"],weather.physics)
    for key in ("solar_east","solar_north","solar_up","roof_amplitude","NAM_cover","GFS_cover","mos_cover"):
        frame[key] = weather[key]
    return pd.DataFrame(frame,index=weather.index,dtype=np.float32),stamps,direct


def discussion_forecast(args,model,archive,meta,x,refs):
    issue,target = meta.issue_utc.to_numpy(),meta.target_start_utc.to_numpy()
    text,stamp = archive.at(issue,30)
    previous = refs.previous_hourly.to_numpy()
    total = np.zeros(len(meta))
    for key,w in model["weights"].items():
        if key=="previous_hourly":
            part = previous
        else:
            coef,ref = joblib.load(args.discussion_fit/(key+".joblib"))
            part = discussion_model.estimate(coef,text,stamp,issue,target,x,refs[ref].to_numpy(),previous)
        total += w*np.asarray(part)
    return total,stamp


def estimates(x,prior,models):
    current = np.isfinite(x.point_cloud.to_numpy())
    hourly = prior.previous_hourly.to_numpy()
    irradiance = np.clip(prior["irradiance_ratio"].to_numpy(),.04,1.2)
    gap = .55*x.roof_amplitude.to_numpy()*(x.point_transmission.to_numpy()-irradiance)
    correction_available = current & np.isfinite(irradiance)
    pred = pd.DataFrame({"previous_hourly":hourly,"previous_discussion":prior.previous_discussion,
                         "point_adjustment":np.where(correction_available,np.clip(hourly+gap,-.02,1.1),hourly)})
    for key,fit in models.items():
        reference = x.point_physics if fit["direct"] else prior.previous_hourly
        part = fit["regressor"].predict(x[fit["columns"]])+reference.to_numpy()
        pred[key] = np.where(current,np.clip(part,-.02,1.1),hourly)
    return pred


def make_inputs(a,inputs,raw,afd,selected,split,mode,history,delay):
    meta,wx,combined,refs = inputs.make(split,mode,history,6)
    x,all_stamps,target_stamp = feature_frame(raw,meta.issue_utc.to_numpy(),meta.target_start_utc.to_numpy(),wx,delay)
    y,discussion_stamp = discussion_forecast(a,selected,afd,meta,wx,refs)
    refs["previous_discussion"] = y
    refs["irradiance_ratio"] = combined.prior_hourly_flux_ratio.to_numpy()
    x["hourly_irradiance"] = refs.irradiance_ratio
    x["forecast_power"] = refs.previous_hourly
    meta["point_latest_bulletin_utc"] = pd.to_datetime(all_stamps,unit="s",utc=True).where(all_stamps>=0)
    meta["point_target_bulletin_utc"] = pd.to_datetime(target_stamp,unit="s",utc=True).where(target_stamp>=0)
    meta["discussion_issued_utc"] = pd.to_datetime(discussion_stamp,unit="s",utc=True).where(discussion_stamp>=0)
    return meta,x,refs


def paired(path,meta,pred):
    data = pd.read_csv(path,usecols=["issue_utc","target_start_utc","step","prediction","observed"])
    for k in ("issue_utc","target_start_utc"):
        np.testing.assert_array_equal(utc_seconds(pd.to_datetime(data[k],format="mixed",utc=True)),meta[k])
    np.testing.assert_array_equal(data.step.to_numpy(),meta.step.to_numpy())
    np.testing.assert_allclose(data.prediction,pred*30.,rtol=0,atol=2e-5)
    np.testing.assert_allclose(data.observed,meta.truth.to_numpy()*30.,rtol=0,atol=2e-5,equal_nan=True)


def run(a):
    discussion_fit = a.discussion_fit/"frozen.json"
    old = json.loads(discussion_fit.read_text())
    signed = mos_model.signature(a)
    original = {**signed,"registration":file_hash(a.discussion_registration),
        "discussion_code":file_hash(Path(discussion.__file__)),"model_code_discussion":file_hash(Path(discussion_model.__file__)),
        "meter_clock_code":file_hash(Path(cloud_bounds.__file__)),"bulletins":file_hash(a.discussions/"bulletins.json"),
        "bulletin_inventory":file_hash(a.discussions/"source.json")}
    if (old["inputs"]!=original or old["validation_sha256"]!=file_hash(a.discussion_fit/"validation_candidates.csv")
            or any(file_hash(a.discussion_fit/k)!=v for k,v in old["models"].items())):
        raise ValueError("Earlier discussion model does not match its source and weights")
    signed.update(discussion_selection=file_hash(discussion_fit),point_data=file_hash(a.points/"bay_point_forecast.npz"),
        point_inventory=file_hash(a.points/"source.json"),parser=file_hash(Path(point_matrix.__file__)),model=file_hash(Path(__file__)))
    inp,raw,afd = mos_model.Inputs(a),point_matrix.PointForecast(a.points),discussion.Discussions(a.discussions)
    dest = a.output/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    freeze,table = dest/"frozen.json",dest/"validation_candidates.csv"
    prior = (a,inp,raw,afd,old)
    if a.phase=="fit":
        if freeze.exists():raise FileExistsError(freeze)
        history = inp.upstream.history(["train","val"])
        train,x,refs = make_inputs(*prior,"train","train",history,30)
        val,vx,vr = make_inputs(*prior,"val","score",history,30)
        first = train.step.to_numpy()<=96
        hx,y,ts = cloud_bounds.historical(inp.archive,a.data)
        _,unique = np.unique(ts,return_index=True)
        ts,y,hx = ts[unique],y[unique],hx.iloc[unique].reset_index(drop=True)
        issue = utc_seconds(pd.to_datetime(ts,unit="s",utc=True).tz_convert(TZ).normalize())-900
        h,_,_ = feature_frame(raw,issue,ts,hx,30)
        cols = list(h.columns)
        both = pd.concat([h,x.loc[first,cols]],ignore_index=True)
        truth = np.r_[y,train.loc[first,"truth"].to_numpy()]
        have = both.point_cloud.notna().to_numpy()
        direct = CatBoostRegressor(iterations=460,depth=7,learning_rate=.05,l2_leaf_reg=8,random_seed=114,
            thread_count=a.threads,allow_writing_files=False,verbose=False)
        direct.fit(both.loc[have,cols],truth[have]-both.loc[have,"point_physics"].to_numpy())
        trainable = first&x.point_cloud.notna().to_numpy()
        local = HistGradientBoostingRegressor(max_iter=170,max_leaf_nodes=12,min_samples_leaf=45,
            max_bins=127,l2_regularization=9,learning_rate=.045,early_stopping=False,random_state=114)
        local.fit(x.loc[trainable],train.loc[trainable,"truth"].to_numpy()-refs.loc[trainable,"previous_hourly"].to_numpy())
        models = {"multiyear_point_weather":{"regressor":direct,"columns":cols,"direct":True},
                  "hourly_point_residual":{"regressor":local,"columns":list(x),"direct":False}}
        ranked = select(val,estimates(vx,vr,models))
        chosen = ranked[0]
        hashes = {}
        for key in chosen["weights"]:
            if key in models:
                path = dest/(key+".joblib")
                joblib.dump(models[key],path,compress=2)
                hashes[path.name] = file_hash(path)
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in ranked]).to_csv(table,index=False)
        last = int(max(ts.max(),train.loc[trainable,"target_start_utc"].max())+900)
        if last>val.issue_utc.min():raise ValueError("Training meter crosses the validation issue")
        save_json(freeze,{**chosen,"inputs":signed,"validation_sha256":file_hash(table),"models":hashes,
            "train_last_end_utc":last,"multi_year_training_quarters":int(have.sum()),"recent_training_quarters":int(trainable.sum())})
        print(chosen,flush=True)
        return
    cfg = json.loads(freeze.read_text())
    if (cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(table) or
            any(file_hash(dest/k)!=v for k,v in cfg["models"].items())):
        raise ValueError("Point weather weights or input sources changed")
    delay = 90 if a.phase=="delay" else 30
    meta,x,refs = make_inputs(*prior,"test","export",inp.upstream.history(["train","val","test"]),delay)
    paired(a.calibrated/"test_predictions.csv.gz",meta,refs.previous_hourly.to_numpy())
    paired(a.discussion_fit/"test_predictions.csv.gz",meta,refs.previous_discussion.to_numpy())
    models = {name[:-7]:joblib.load(dest/name) for name in cfg["models"]}
    candidates = estimates(x,refs,models)
    y = sum(w*candidates[k].to_numpy() for k,w in cfg["weights"].items())
    root = a.output/("delay90" if a.phase=="delay" else "")
    folder = root/"skippd_2019/d1"
    folder.mkdir(parents=True,exist_ok=True)
    save_predictions(folder/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    first = meta.step<=96
    save_json(folder/"test.json",{**Scoring(meta[first]).metrics(y[first]),"selection_sha256":file_hash(freeze)})
    score = audit(root,a.data,"skippd",1,"d1")
    df = pd.read_csv(folder/"test_predictions.csv.gz")
    stamp = lambda k:pd.to_datetime(df[k],format="mixed",utc=True)
    origin,latest,target = (stamp(k) for k in ("issue_utc","point_latest_bulletin_utc","point_target_bulletin_utc"))
    age = (origin-latest).dt.total_seconds()/60.
    if ((age<delay).any() or (age>1440).any() or (target>latest).any() or
            (stamp("discussion_issued_utc")+pd.Timedelta(minutes=30)>origin).any() or
            (stamp("station_latest_cycle_utc")+pd.Timedelta(hours=6)>origin).any() or
            (stamp("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>origin).any() or
            (stamp("bias_history_end_utc")>origin).any() or cfg["train_last_end_utc"]>meta.issue_utc.min()):
        raise ValueError("A source crossed the forecast issue")
    valid = df.scored & df.observed.notna()
    save_json(folder/"point_audit.json",{"previous_reproduced":True,"discussion_reproduced":True,"delay_minutes":delay,
        "minimum_age_minutes":float(age.min()),"scored_with_point_forecast":int((valid&target.notna()).sum()),
        "scored_meter_points":int(valid.sum()),"maximum_interpolation_hours":3})
    print(a.phase,score,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance",
              "discussions","discussion-fit","discussion-registration","points","registration","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","test","delay"),required=True)
    p.add_argument("--threads",type=int,default=3)
    args = p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

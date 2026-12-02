"""Fit signed error calibrators on the sealed out-of-sample online-bias history."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from open_solar.audit import audit
from open_solar.aus_taf import FIELDS
from open_solar.civil_day import verify as verify_civil
from open_solar.gefcom_aus_taf_inputs import IssuedTAF
from open_solar.gefcom_flux_inputs import ShortwaveArchive
from open_solar.gefcom_point_cfs import CASES, LOCATION
from open_solar.jma_inputs import cloud_transmission
from open_solar.run import Scoring, file_hash, save_json
from open_solar.sixhour_weather import Forecast

KEYS = ["zone","issue_utc","target_start_utc","target_end_utc","step"]
PRODUCTS = {"history":"", "official":"official_rolling","delay":"delay_sensitivity"}
CANDIDATES = ("online","direct","raw_mixture","calibrated_mixture","online_half_direct","online_half_calibrated")
EVENTS = (-1, 0, 1)
SIDE = ("overforecast","ordinary","underforecast")
SOURCE = None


def read(path):
    return json.loads(path.read_text())


def seconds(series):
    ts = pd.to_datetime(series,format="mixed",utc=True)
    return ts.astype("datetime64[s, UTC]").astype("int64").where(ts.notna(),-1).to_numpy()


def meter_path(data, task, formal=False):
    root = data/"gefcom2014_solar/Solar"
    if formal and task==15:
        return root/"Solution to Task 15/Solution to Task 15.csv"
    n=task+int(formal)
    return root/f"Task {n}/train{n}.csv"


def original_power(path, zone, end):
    src = pd.read_csv(path,usecols=["ZONEID","TIMESTAMP","POWER"])
    src["end"]=seconds(pd.to_datetime(src.TIMESTAMP,format="%Y%m%d %H:%M",utc=True))
    index=pd.MultiIndex.from_arrays([zone,end],names=["ZONEID","end"])
    return src.set_index(["ZONEID","end"]).POWER.reindex(index).to_numpy()


def issue_boundary(config, clock, product, task):
    month=pd.Timestamp(config["archive"]["official_first_month"])+pd.DateOffset(months=task-1)
    first=month.tz_localize("UTC")
    if clock=="local":
        first=first.tz_convert(config["archive"]["site_clock"]).ceil("D")
    return int(first.timestamp())-3600*(product=="d1")


def clock_values(frame,k):
    return seconds(frame[k])


def grid(lat, lon, zone):
    a,b=LOCATION[zone]
    d=(lat-a)**2+((lon-b)*np.cos(np.deg2rad(a)))**2
    ids=np.argsort(d,kind="stable")[:9]
    w=1./np.maximum(d[ids[:4]],1e-10)
    return ids,w/w.sum()


class Sources:
    def __init__(self,args):
        self.args=args
        self.cfg=read(args.registration)
        if tuple(self.cfg["candidates"])!=CANDIDATES:
            raise ValueError("Fixed probability candidates do not match preregistration")
        self.snapshot=dict(row.split("  ",1)[::-1] for row in args.snapshot.read_text().splitlines())
        self.online,self.canberra=[args.release/"evidence"/key for key in ("online_bias","canberra_taf")]
        self.traces=args.release/"references/online_bias/trace"
        self.online_seal,self.canberra_seal=[read(p/"selection.json") for p in (self.online,self.canberra)]
        self.snapshot_signature=file_hash(args.snapshot)
        self.online_signature=self.sign(self.online/"selection.json")
        self.canberra_signature=self.sign(self.canberra/"selection.json")
        self.cfs=ShortwaveArchive(args.cfs,args.cfs_manifest)
        self.jma=Forecast(args.jma)
        self.taf=IssuedTAF(args.taf)
        self.weather_code={"cfs_archive":self.cfs.digest,"jma_archive":file_hash(args.jma),"taf_archive":self.taf.digest}
        with np.load(args.jma,allow_pickle=False) as source:
            self.jma_grid={zone:grid(source["lat"],source["lon"],zone) for zone in LOCATION}
        self.cfs_grid={zone:grid(self.cfs.lat,self.cfs.lon,zone) for zone in LOCATION}

    def sign(self,path):
        key=str(path.relative_to(self.args.release))
        digest=file_hash(path)
        if self.snapshot.get(key)!=digest:
            raise ValueError(f"Input not in the existing signed delivery snapshot: {key}")
        return digest

    def source_case(self,clock,product,task,stage):
        rel=Path(f"gefcom_task_{task:02d}")/product
        key=str(Path(clock)/rel/"frozen.json")
        upstream={name:self.sign(p) for name,p in (("online_frozen",self.online/key),("canberra_frozen",self.canberra/key))}
        ca=read(self.canberra/key)
        online=read(self.online/key)
        if (upstream["online_frozen"]!=self.online_seal[key] or upstream["canberra_frozen"]!=self.canberra_seal[key]
                or online["inputs"]["incumbent"]!=upstream["canberra_frozen"]):
            raise ValueError("Different incumbent identity from the previously frozen predictor")
        if self.weather_code!={"cfs_archive":ca["inputs"]["flux_archive"],"jma_archive":ca["inputs"]["four_cycles"],"taf_archive":ca["inputs"]["taf_data"]}:
            raise ValueError("Weather inputs differ from those signed by the Canberra predecessor")
        branch=PRODUCTS[stage]
        parent=self.online/clock/branch/rel
        trace=self.traces/clock/rel
        old_forecast=self.canberra/clock/branch/rel/"test_predictions.csv.gz"
        forecast=parent/"test_predictions.csv.gz"
        tracer=trace/(stage+".csv.gz")
        receipt=trace/(stage+".json")
        pred_audit=parent/"online_bias_audit.json"
        upstream.update(online_forecast=self.sign(forecast),canberra_forecast=self.sign(old_forecast),
                        trace=self.sign(tracer),trace_receipt=self.sign(receipt),online_audit=self.sign(pred_audit))
        published=read(receipt)
        proof=read(pred_audit)
        if (published["trace_predictions_sha256"]!=upstream["trace"] or published["original_forecast_sha256"]!=upstream["canberra_forecast"]
            or published["canberra_frozen_sha256"]!=upstream["canberra_frozen"]
            or published["canberra_selection_sha256"]!=self.canberra_signature or not published["original_time_and_value_match"]
            or proof["output_sha256"]!=upstream["online_forecast"] or proof["paired_prior_forecast_sha256"]!=upstream["canberra_forecast"]
            or proof["selection_sha256"]!=self.online_signature or not proof["completed_meter_only_verified"]
            or proof["frozen_weight"]!=online["weight"]):
            raise ValueError("Trace contents do not match previous exact online source or original observations")
        full=pd.read_csv(forecast,low_memory=False)
        rows=full.loc[full.scored].copy().reset_index(drop=True)
        for col in KEYS[1:4]:
            rows[col]=seconds(rows[col])
        data=pd.read_csv(tracer)
        if any(not np.array_equal(rows[k],data[k]) for k in KEYS) or rows.duplicated(KEYS).any():
            raise ValueError("Original weather/geometry sidecar changed target or issue keys")
        if (not np.allclose(rows.baseline_prediction,data.prediction,rtol=0,atol=5.01e-9)
                or not np.allclose(rows.observed,data.truth,rtol=0,atol=5.01e-9,equal_nan=True)):
            raise ValueError("Online history differs from its exact former weather predictor or labels")
        meter=meter_path(self.args.data,task,stage!="history")
        upstream["raw_meter"]=file_hash(meter)
        if proof["meter_sha256"]!=upstream["raw_meter"] or published["source_meter_sha256"]!=upstream["raw_meter"]:
            raise ValueError("Meter archive differs from the issued predecessor receipt")
        if not np.allclose(rows.observed,original_power(meter,rows.zone,rows.target_end_utc),rtol=0,atol=1e-7,equal_nan=True):
            raise ValueError("Observed labels do not match exact original meter CSV by UTC end hour")
        if (rows.history_end_utc.notna().any() and (seconds(rows.history_end_utc)>rows.issue_utc).any()
                or (rows.issue_utc>rows.target_start_utc).any() or not rows.target_end_utc.eq(rows.target_start_utc+3600).all()):
            raise ValueError("Original operational history chronology disagrees")
        meter_delay=self.cfg["clock"]["delay_meter_minutes" if stage=="delay" else "primary_meter_minutes"]*60
        meter_clock=clock_values(rows,"online_bias_meter_until_utc")
        if ((meter_clock>=0)&(meter_clock+meter_delay>rows.issue_utc)).any() or proof["meter_delay_seconds"]!=meter_delay:
            raise ValueError("Matched strong incumbent uses late measured power")
        validation_latest=None
        if stage=="history":
            prior_val=trace/"validation.csv.gz"
            val_note=trace/"validation.json"
            upstream.update(online_weight_val=self.sign(prior_val),online_weight_receipt=self.sign(val_note))
            if (upstream["online_weight_val"]!=online["inputs"]["validation_predictions"]
                 or upstream["online_weight_receipt"]!=online["inputs"]["validation_trace_receipt"]
                 or read(val_note)["train_until_utc"]!=ca["train_until_utc"]):
                raise ValueError("Unable to prove original residual learner and weight chronology")
            original=pd.read_csv(prior_val,usecols=["issue_utc","target_end_utc","truth"])
            validation_latest=int(original.loc[original.truth.notna(),"target_end_utc"].max())
            if validation_latest<=ca["train_until_utc"] or original.issue_utc.min()<ca["train_until_utc"]:
                raise ValueError("Original online weight validation is not truly after original train")
        first_full=int(seconds(full.issue_utc).min())
        rows["target_power"]=rows.observed
        rows["point_clear"]=data.point_clear
        rows["point_elevation"]=data.point_elevation
        return full,rows,upstream,validation_latest,first_full

    def weather(self,rows,stage):
        issue,start=[rows[k].to_numpy(dtype=np.int64) for k in ("issue_utc","target_start_utc")]
        midpoint=start+1800
        ending=(midpoint//21600+1)*21600
        if not np.array_equal(clock_values(rows,"interval_target_end_utc"),ending):
            raise ValueError("Wrong native CFS target interval")
        cfsdelay=self.cfg["clock"]["cfs_hours"]
        tafmin=self.cfg["clock"]["delay_taf_minutes" if stage=="delay" else "primary_taf_minutes"]
        result={k:np.full(len(rows),np.nan) for k in self.cfg["weather"]}
        for zone in LOCATION:
            where=np.flatnonzero(rows.zone.eq(zone))
            issue_on,target_on=issue[where],midpoint[where]
            cells,w=self.cfs_grid[zone]
            for offset,key in ((0,"cfs_transmission"),(21600,"cfs_revision")):
                _,ratios,stamp=self.cfs.lookup(issue_on-offset,ending[where],cells,cfsdelay)
                clock_name="interval_current_cycle_utc" if offset==0 else "interval_prior_cycle_utc"
                if not np.array_equal(stamp,clock_values(rows,clock_name)[where]):
                    raise ValueError("Native CFS cycle or delivery delay differs from the matched prior")
                ratio=ratios[:,:4]@w
                result[key][where]=ratio if offset==0 else result["cfs_transmission"][where]-ratio
            cells,w=self.jma_grid[zone]
            for offset,key in ((0,"jma_transmission"),(21600,"jma_revision")):
                forecast,cycle,arrival=self.jma.lookup(issue_on-offset,target_on,cells)
                prefix="point_" if offset==0 else "point_old_"
                if not (np.array_equal(cycle,clock_values(rows,prefix+"cycle_utc")[where]) and np.array_equal(arrival,clock_values(rows,prefix+"received_utc")[where])):
                    raise ValueError("Issued JMA interpolation replaced or outran an original forecast")
                value=cloud_transmission(forecast)[:,:4]@w
                result[key][where]=value if offset==0 else result["jma_transmission"][where]-value
        vals,clock=self.taf.archive.lookup(issue,start,start+3600,tafmin)
        if not np.array_equal(clock["source_rows"],rows.taf_original_source_row) or any(not np.array_equal(clock[k],clock_values(rows,"taf_"+k+"_utc")) for k in ("release","issued","start","end")):
            raise ValueError("Canberra operational bulletin is different from exact prior weather")
        for field,source in (("taf_cloud","cloud_reported"),("taf_change_cloud","change_cloud_reported"),("taf_rain","rain")):
            result[field]=vals[:,FIELDS.index(source)]
        time=pd.to_datetime(start,unit="s",utc=True)
        scale=np.clip(rows.point_clear.to_numpy(),self.cfg["scale"]["denominator_floor"],1.1)
        result.update(nwp_disagreement=result["cfs_transmission"]-result["jma_transmission"],point_clear=rows.point_clear,
                      point_elevation=rows.point_elevation,clock_sin=np.sin(2*np.pi*(time.hour+.5)/24),clock_cos=np.cos(2*np.pi*(time.hour+.5)/24),
                      season_sin=np.sin(2*np.pi*time.dayofyear/365.25),season_cos=np.cos(2*np.pi*time.dayofyear/365.25),zone=rows.zone,
                      issued_power_normalized=rows.prediction/scale,underlying_canberra_difference=rows.baseline_prediction-rows.prediction,
                      underlying_cfs_difference=rows.operational_prediction-rows.prediction,as_of_meter_support=rows.online_bias_effective_count)
        return pd.DataFrame(result)[self.cfg["weather"]]


def available(x,cfg):
    return (x.point_clear.to_numpy()>=cfg["scale"]["daylight_minimum"]) & np.isfinite(x[["cfs_transmission","jma_transmission"]].to_numpy()).any(axis=1)


def labels(rows,cfg):
    spec=cfg["scale"]
    clear=np.clip(rows.point_clear.to_numpy(),spec["denominator_floor"],1.1)
    limit=np.maximum(spec["severity_capacity_floor"]/clear,spec["severity_clear_fraction"])
    values=np.clip((rows.target_power-rows.prediction).to_numpy()/clear,-spec["normalized_residual_cap"],spec["normalized_residual_cap"])
    event=np.where(values<=-limit,-1,np.where(values>=limit,1,0))
    return clear,limit,values,event


def partitions(rows,config,clock,product,task,prior_end):
    first=issue_boundary(config,clock,product,task)
    embargo=first-config["archive"]["formal_embargo_hours"]*3600
    issue,end=[rows[k].to_numpy() for k in ("issue_utc","target_end_utc")]
    valid=(issue>=prior_end)&(end<=embargo)
    days=np.unique(issue[valid]//86400)
    if len(days)<35:
        raise ValueError("Not enough pre-formal issued days after authentic earlier predictor freeze")
    cal,select=(int(days[int(len(days)*config["archive"][k])]*86400) for k in ("history_train_day_share","history_calibration_end_share"))
    return (valid&(end<=cal), valid&(issue>=cal)&(end<=select), valid&(issue>=select)),(first,embargo,cal,select)


def logp(p):
    log=np.log(np.clip(p,1e-7,1.))
    return log-log.mean(axis=1,keepdims=True)


def fit_prob_calibration(p,event,prior,cfg):
    counts=np.bincount(event+1,minlength=3)
    if len(event)>=cfg["minimum_calibration_daylight"] and counts.min()>=cfg["minimum_calibration_class_count"]:
        model=LogisticRegression(C=cfg["calibration"]["logistic_c"],max_iter=200,solver="lbfgs").fit(logp(p),event)
        return "multinomial",model,counts
    if not len(event):
        return "none",None,counts
    strength=cfg["calibration"]["dirichlet_strength"]
    posterior=(counts+strength*prior)/(counts.sum()+strength)
    model=np.log(np.maximum(posterior,1e-7))-np.log(np.maximum(p.mean(axis=0),1e-7))
    return "smoothed_prior",model,counts


def fit_model(rows,x,select,cfg):
    train,calibration,_=select
    active=available(x,cfg)&rows.target_power.notna().to_numpy()
    train,cal=active&train,active&calibration
    clear,_,y,event=labels(rows,cfg)
    counts=np.bincount(event[train]+1,minlength=3)
    prior=(counts+1)/(counts.sum()+3)
    result={"prior":prior,"train_counts":counts,"train_rows":int(train.sum()),"cal_rows":int(cal.sum()),
            "cal_counts":np.bincount(event[cal]+1,minlength=3),"cal_mode":"no_fit","active":False}
    if counts.min()<cfg["minimum_fit_class_count"]:
        return result
    w=clear[train]**2
    spec=cfg["mixture"]
    direct=HistGradientBoostingRegressor(**spec).fit(x.loc[train],y[train],sample_weight=w)
    mixture=HistGradientBoostingClassifier(**spec).fit(x.loc[train],event[train],sample_weight=w)
    components={}
    for k,n in zip(EVENTS,counts):
        which=train&(event==k)
        if n>=cfg["minimum_magnitude_class_count"]:
            components[k]=HistGradientBoostingRegressor(**spec).fit(x.loc[which],y[which],sample_weight=clear[which]**2)
        else:
            components[k]=float(np.average(y[which],weights=clear[which]**2))
    probs=mixture.predict_proba(x.loc[cal]) if cal.any() else np.empty((0,3))
    method,adjust,_=fit_prob_calibration(probs,event[cal],prior,cfg)
    return {**result,"cal_mode":method,"adjust":adjust,"classifier":mixture,"direct":direct,"components":components,"active":True}


def forecasts(rows,x,fit,cfg):
    base=rows.prediction.to_numpy()
    y=pd.DataFrame({m:base.copy() for m in CANDIDATES})
    clear=np.clip(rows.point_clear.to_numpy(),cfg["scale"]["denominator_floor"],1.1)
    spec=cfg["scale"]
    limit=np.maximum(spec["severity_capacity_floor"]/clear,spec["severity_clear_fraction"])
    weather_available=available(x,cfg)
    use=weather_available&fit["active"]
    raw=np.tile(fit["prior"],(len(rows),1))
    adjustment=raw.copy()
    conditional=np.zeros_like(raw)
    if use.any():
        feats=x.loc[use]
        clf=fit["classifier"]
        if not np.array_equal(clf.classes_,EVENTS):
            raise ValueError("Fixed probability class identities changed")
        raw[use]=clf.predict_proba(feats)
        adjustment[use]=raw[use]
        if fit["cal_mode"]=="multinomial":
            adjustment[use]=fit["adjust"].predict_proba(logp(raw[use]))
        elif fit["cal_mode"]=="smoothed_prior":
            adjustment[use]=softmax(logp(raw[use])+fit["adjust"],axis=1)
        needs=limit[use]
        cap=spec["normalized_residual_cap"]
        for i,k in enumerate(EVENTS):
            reg=fit["components"][k]
            estimate=reg if isinstance(reg,float) else reg.predict(feats)
            lo,hi=((-cap,-needs),(-needs,needs),(needs,cap))[i]
            conditional[use,i]=np.clip(estimate,lo,hi)
        dirs={"direct":fit["direct"].predict(feats),"raw_mixture":np.sum(raw[use]*conditional[use],axis=1),
              "calibrated_mixture":np.sum(adjustment[use]*conditional[use],axis=1)}
        bound=spec["maximum_output_shift"]
        for key,values in dirs.items():
            y.loc[use,key]=np.clip(base[use]+np.clip(values*clear[use],-bound,bound),-.02,1.1)
    y["online_half_direct"]=(y.online+y.direct)/2
    y["online_half_calibrated"]=(y.online+y.calibrated_mixture)/2
    info={"tail_enabled":use,"weather_daylight":weather_available,"scale":clear,"severe_barrier":limit}
    for k,name in enumerate(SIDE):
        for pref,vals in (("raw_",raw),("calibrated_",adjustment),("conditional_",conditional)):
            info[pref+name]=vals[:,k]
    return y,pd.DataFrame(info)


def score(rows,y,clock):
    ts=pd.to_datetime(rows.target_start_utc,unit="s",utc=True).dt.tz_convert("Australia/Sydney" if clock=="local" else "UTC")
    dummy=pd.DataFrame({"zone":rows.zone,"truth":rows.target_power,"month":ts.dt.year*100+ts.dt.month})
    return Scoring(dummy).metrics(y)


def fit_one(args,clock,product,task):
    sc=SOURCE
    cfg=sc.cfg
    _,rows,hashes,prior_end,_=sc.source_case(clock,product,task,"history")
    split,dates=partitions(rows,cfg,clock,product,task,prior_end)
    x=sc.weather(rows,"history")
    model=fit_model(rows,x,split,cfg)
    y,_=forecasts(rows,x,model,cfg)
    valid=split[2]
    candidates=[{"candidate":k,**score(rows.loc[valid],y.loc[valid,k],clock)} for k in CANDIDATES]
    pick=max(candidates,key=lambda k:k["rmse_accuracy"])
    if (int((valid&available(x,cfg)&rows.target_power.notna().to_numpy()).sum())<cfg["minimum_selection_daylight"]
            or pick["rmse_accuracy"]-candidates[0]["rmse_accuracy"]<cfg["minimum_selection_benefit_pp"]):
        pick=candidates[0]
    path=args.output/clock/f"gefcom_task_{task:02d}"/product
    path.mkdir(parents=True,exist_ok=True)
    parameters=path/"model.joblib"
    validation=path/"selection_candidates.csv"
    joblib.dump(model,parameters,compress=2)
    pd.DataFrame(candidates).to_csv(validation,index=False)
    first,embargo,calibration,selection=dates
    _,_,_,truth_event=labels(rows,cfg)
    group_rows={}
    for name,m in zip(("train","calibration","selection"),split):
        useful=m&available(x,cfg)&rows.target_power.notna().to_numpy()
        group_rows[name]={"rows":int(m.sum()),"eligible_daylight":int(useful.sum()),"first_issue":int(rows.issue_utc[m].min()),
                          "last_meter":int(rows.target_end_utc[m&rows.target_power.notna().to_numpy()].max()),
                          "daylight_events":np.bincount(truth_event[useful]+1,minlength=3).tolist()}
    save_json(path/"frozen.json",{**pick,"model_sha256":file_hash(parameters),"validation_sha256":file_hash(validation),
              "historical_predecessors":hashes,"archive_snapshot_sha256":sc.snapshot_signature,"source_code_sha256":file_hash(Path(__file__)),
              "registration_sha256":file_hash(args.registration),"weather_sources":sc.weather_code,"history_old_online_weight_last_meter":prior_end,
              "formal_first_issue_utc":first,"history_embargo_utc":embargo,"calibration_start_utc":calibration,"selection_start_utc":selection,
              "fit_summary":group_rows,"calibration_method":model["cal_mode"],"fit_available":model["active"],"previous_selection_rmse_accuracy":candidates[0]["rmse_accuracy"],
              "train_priors":model["prior"].tolist()})
    print(clock,product,task,pick["candidate"],model["cal_mode"],group_rows["train"]["daylight_events"],flush=True)


def replay_one(args,clock,product,task):
    sc=SOURCE
    cfg=sc.cfg
    group=Path(f"gefcom_task_{task:02d}")/product
    path=args.output/clock/group
    selection=args.output/"selection.json"
    sealed=read(selection)
    frozen=read(path/"frozen.json")
    if (len(sealed)!=45 or sealed[str((path/"frozen.json").relative_to(args.output))]!=file_hash(path/"frozen.json")
        or frozen["model_sha256"]!=file_hash(path/"model.joblib") or frozen["validation_sha256"]!=file_hash(path/"selection_candidates.csv")
        or frozen["registration_sha256"]!=file_hash(args.registration) or frozen["archive_snapshot_sha256"]!=sc.snapshot_signature
        or frozen["source_code_sha256"]!=file_hash(Path(__file__))):
        raise ValueError("Missing original case freeze or changed precursor archive")
    model=joblib.load(path/"model.joblib")
    for stage in ("official","delay"):
        full,rows,assigned,_,actual_start=sc.source_case(clock,product,task,stage)
        if actual_start!=frozen["formal_first_issue_utc"] or frozen["fit_summary"]["selection"]["last_meter"]>actual_start-cfg["archive"]["formal_embargo_hours"]*3600:
            raise ValueError("Historical labels crossed the actual first formal issue embargo")
        x=sc.weather(rows,stage)
        y,trans=forecasts(rows,x,model,cfg)
        keep=full.scored.to_numpy()
        picked=y[frozen["candidate"]].to_numpy()
        full["prequential_online_prediction"]=full.prediction
        full["proxy_prediction"]=full.prediction
        full["point_prediction"]=full.prediction
        full.loc[keep,"proxy_prediction"]=y.direct.to_numpy()
        full.loc[keep,"point_prediction"]=y.calibrated_mixture.to_numpy()
        full.loc[keep,"prediction"]=picked
        folder=args.output/clock/PRODUCTS[stage]/group
        folder.mkdir(parents=True,exist_ok=True)
        q=folder/"test_predictions.csv.gz"
        full.to_csv(q,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2})
        side=folder/"prequential_tail_trace.csv.gz"
        pd.concat([rows[KEYS],x,trans,y.add_prefix("forecast_")],axis=1).to_csv(side,index=False,float_format="%.8f",compression="gzip")
        ss,rg=file_hash(selection),file_hash(args.registration)
        save_json(folder/"test.json",{**score(rows,picked,clock),"selection_sha256":ss,"registration_sha256":rg})
        meter=meter_path(args.data,task,True)
        verified=verify_civil(folder,meter,ss,rg) if clock=="local" else audit(args.output/clock/PRODUCTS[stage],args.data,"gefcom",task,product,truth_csv=meter)
        save_json(folder/"prequential_tail_audit.json",{"forecast_sha256":file_hash(q),"trace_sha256":file_hash(side),"input_receipts":assigned,
                  "actual_first_formal_issue":actual_start,"train_latest_meter":frozen["fit_summary"]["train"]["last_meter"],
                  "calibration_latest_meter":frozen["fit_summary"]["calibration"]["last_meter"],"selection_latest_meter":frozen["fit_summary"]["selection"]["last_meter"],
                  "eligible_observed":int((trans.tail_enabled&rows.target_power.notna()).sum()),"candidate":frozen["candidate"]})
        print(stage,clock,product,task,verified["rmse_accuracy"],flush=True)


def run_one(work):
    a,c,p,t=work
    with threadpool_limits(limits=1):
        return fit_one(a,c,p,t) if a.phase=="fit" else replay_one(a,c,p,t)


def main():
    global SOURCE
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("release","snapshot","registration","data","cfs","cfs-manifest","jma","taf","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","replay"),required=True)
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    p.add_argument("--jobs",type=int,default=8)
    args=p.parse_args()
    if args.phase=="seal":
        paths=sorted(f"{c}/gefcom_task_{t:02d}/{h}/frozen.json" for c,h in CASES for t in range(1,16))
        save_json(args.output/"selection.json",{r:file_hash(args.output/r) for r in paths})
        return
    SOURCE=Sources(args)
    incoming=[(args,c,p,t) for t in args.tasks for c,p in CASES]
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("fork")) as executor:
        list(executor.map(run_one,incoming))


if __name__=="__main__":
    main()

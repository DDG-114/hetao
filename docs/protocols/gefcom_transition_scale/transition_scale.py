"""One-stage cloud-transition residual shrinkage on prior GEFCom forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import prequential_tail as prior
from open_solar.audit import audit
from open_solar.civil_day import verify as verify_civil
from open_solar.run import file_hash, save_json

MODES=("online","geometry_half","geometry","transition_half","transition")
KEYS=prior.KEYS
CASES=prior.CASES
SOURCE=None
POLICY=None


def read(path):
    return json.loads(path.read_text())


def representative(a,b):
    cells=np.column_stack((a,b))
    n=np.isfinite(cells).sum(axis=1)
    return np.divide(np.nansum(cells,axis=1),n,out=np.full(len(n),np.nan),where=n>0)


def states(x,config):
    p=config["weather"]
    mean=representative(x.cfs_transmission,x.jma_transmission)
    revision=representative(x.cfs_revision,x.jma_revision)
    cloud=np.searchsorted(p["transmission_regime_edges"],mean,side="right")
    cloud[~np.isfinite(mean)]=3
    shift=np.where(revision<=-p["transition_absolute_revision"],1,np.where(revision>=p["transition_absolute_revision"],2,0))
    shift[~np.isfinite(revision)]=3
    over=abs(x.cfs_transmission-x.jma_transmission).to_numpy()
    disagreement=np.where(over>=p["disagreement_absolute"],1,np.where(np.isfinite(over),0,2))
    return cloud,shift,disagreement,mean,revision


def matrix(rows,x,config):
    s=config["scale"]
    p=config["weather"]
    clear=np.clip(x.point_clear.to_numpy(),s["scale_floor"],1.1)
    amplitude=np.clip(rows.prediction.to_numpy()/clear,0.,1.4)-s["forecast_fraction_center"]
    elevation=x.point_elevation.to_numpy()
    solar=np.digitize(elevation,s["solar_elevation_edges"])
    horizon=(rows.target_end_utc.to_numpy()-rows.issue_utc.to_numpy())/3600.
    lead=np.searchsorted(p["lead_hour_edges"],horizon,side="right")
    angle=2*np.pi*((rows.target_start_utc.to_numpy()//3600)%24+.5-p["solar_noon_utc_hour"])/24
    rising=np.sin(angle)<0
    base={"intercept":np.ones(len(rows)),"amplitude":amplitude,"elevation":elevation-.5,
          "rising":rising.astype(float),"amplitude_elevation":amplitude*(elevation-.5),
          "annual_sin":x.season_sin.to_numpy(),"annual_cos":x.season_cos.to_numpy()}
    for i in range(2,4):
        base[f"station_{i}"]=rows.zone.eq(i).to_numpy(dtype=float)
    for i in range(1,4):
        base[f"solar_{i}"]=np.asarray(solar==i,dtype=float)
        base[f"lead_{i}"]=np.asarray(lead==i,dtype=float)
        base[f"amplitude_lead_{i}"]=amplitude*(lead==i)
    cloud,shift,gap,mean,revision=states(x,config)
    advanced={"weather_projection":np.nan_to_num(mean-.7,nan=0.),"weather_revision":np.nan_to_num(revision,nan=0.),
              "weather_taf_cloud":np.nan_to_num(x.taf_cloud.to_numpy()-.6,nan=0.),"weather_taf_rain":np.nan_to_num(x.taf_rain.to_numpy(),nan=0.)}
    interactions={}
    for label,categories in (("cloud",cloud),("shift",shift),("gap",gap)):
        for i in range(1,3 if label=="gap" else 4):
            present=np.asarray(categories==i,dtype=float)
            advanced[f"weather_{label}_{i}"]=present
            interactions[f"interaction_amplitude_{label}_{i}"]=amplitude*present
            interactions[f"interaction_late_{label}_{i}"]=present*(lead>=2)
    trace={"transition_cloud_level":cloud,"transition_revision_state":shift,"transition_disagreement_state":gap,"transition_lead_bucket":lead,
           "transition_solar_bucket":solar,"transition_clear_scale":clear,"transition_amplitude":amplitude}
    return pd.DataFrame(base),pd.DataFrame(base|advanced|interactions),pd.DataFrame(trace)


def eligible(x,config):
    return ((x.point_clear.to_numpy()>=config["scale"]["daylight_minimum"]) & (x.point_elevation.to_numpy()>0)
            & np.isfinite(x[["cfs_transmission","jma_transmission"]].to_numpy()).any(axis=1))


def coeff(x,label,weights,config):
    pen=config["penalty"]
    form=np.asarray(x,dtype=float)
    constraint=np.asarray([pen["intercept"] if c=="intercept" else pen["weather"] if c.startswith("weather_") else
                           pen["interaction"] if c.startswith("interaction_") else pen["geometry"] for c in x])
    scaled=form*weights[:,None]
    return np.linalg.solve(form.T@scaled+np.diag(constraint),scaled.T@label)


def fit_design(z,x,rows,frame,mask,config):
    ground=rows.target_power.to_numpy()
    usable=mask&eligible(x,config)&np.isfinite(ground)
    if not usable.any():
        raise ValueError("No original completed meter observations in daylight transition fit")
    spec=config["scale"]
    clear=z.transition_clear_scale.to_numpy()
    label=np.clip((ground-rows.prediction.to_numpy())/clear,-spec["signed_residual_cap"],spec["signed_residual_cap"])
    return {name:coeff(s.loc[usable],label[usable],clear[usable]**2,config) for name,s in frame.items()}


def estimate(rows,x,frame,trace,parameters,config):
    use=eligible(x,config)
    possible=rows.prediction.to_numpy()
    cap=config["scale"]["power_correction_bound"]
    scale=trace.transition_clear_scale.to_numpy()
    got={"online":possible}
    for name in ("geometry","transition"):
        delta=np.clip((frame[name].to_numpy()@parameters[name])*scale,-cap,cap)
        right=np.where(use,(possible+delta).clip(-.02,1.1),possible)
        got[name]=right
        got[name+"_half"]=(right+possible)/2
    return pd.DataFrame(got)[list(MODES)]


def blocks(rows,online_last,deadline,config):
    spec=config["historical_eligibility"]
    issue,end=[rows[k].to_numpy() for k in ("issue_utc","target_end_utc")]
    allow=(issue>=online_last)&(end<=deadline)
    months=pd.DatetimeIndex(pd.to_datetime(issue,unit="s",utc=True)).tz_convert(None).to_period("M")
    selected=[]
    for month in months[allow].unique().sort_values():
        first=int(month.start_time.tz_localize("UTC").timestamp())
        end_month=int((month+1).start_time.tz_localize("UTC").timestamp())
        train=allow&(end<=first)
        valid=allow&(issue>=first)&(end<=end_month)
        train_days=len(np.unique(issue[train]//86400))
        days=len(np.unique(issue[valid]//86400))
        if train_days>=spec["minimum_training_days"] and days>=spec["minimum_validation_days_per_calendar_month"]:
            selected.append((str(month),first,end_month,train,valid,train_days,days))
    return allow,selected[-spec["maximum_preformal_calendar_blocks"]:]


def run_fit(args,clock,product,task):
    source,config=SOURCE,POLICY
    _,rows,inputs,online_last,_=source.source_case(clock,product,task,"history")
    formal=prior.issue_boundary(source.cfg,clock,product,task)
    deadline=formal-config["historical_eligibility"]["formal_embargo_hours"]*3600
    x=source.weather(rows,"history")
    geom,transition,trace=matrix(rows,x,config)
    frames={"geometry":geom,"transition":transition}
    allowed,periods=blocks(rows,online_last,deadline,config)
    trials=[]
    notes=[]
    for label,start,end,train,valid,train_days,valid_days in periods:
        pars=fit_design(trace,x,rows,frames,train,config)
        predictions=estimate(rows,x,frames,trace,pars,config)
        estimates={m:prior.score(rows.loc[valid],predictions.loc[valid,m],clock)["rmse_accuracy"] for m in MODES}
        for key,value in estimates.items():
            trials.append({"calendar_block":label,"candidate":key,"rmse_accuracy":value,"gain_pp":value-estimates["online"]})
        notes.append({"block":label,"first_issue":start,"final_boundary":end,"last_training_meter":int(rows.target_end_utc[train&rows.target_power.notna()].max()),
                      "first_validation_issue":int(rows.issue_utc[valid].min()),"last_validation_meter":int(rows.target_end_utc[valid&rows.target_power.notna()].max()),
                      "training_utc_days":train_days,"validation_utc_days":valid_days,"training_rows":int(train.sum()),"validation_rows":int(valid.sum())})
    means={m:0. for m in MODES}
    success={m:0 for m in MODES}
    choice="online"
    if len(periods)>=config["historical_eligibility"]["minimum_preformal_calendar_blocks"]:
        for m in MODES[1:]:
            gains=[a["gain_pp"] for a in trials if a["candidate"]==m]
            means[m]=float(np.mean(gains))
            success[m]=sum(g>0 for g in gains)
        legitimate=[m for m in MODES[1:] if means[m]>=config["selection"]["required_mean_gain_pp"] and 2*success[m]>len(periods)]
        if legitimate:
            choice=max(legitimate,key=lambda m:means[m])
    final=fit_design(trace,x,rows,frames,allowed,config)
    path=args.output/clock/f"gefcom_task_{task:02d}"/product
    path.mkdir(exist_ok=True,parents=True)
    fit=path/"ridge.json"
    save_json(fit,{m:{k:float(v) for k,v in zip(frames[m],values)} for m,values in final.items()})
    checks=path/"calendar_validation.csv"
    pd.DataFrame(trials,columns=["calendar_block","candidate","rmse_accuracy","gain_pp"]).to_csv(checks,index=False)
    save_json(path/"frozen.json",{"candidate":choice,"validation_gain_pp":means,"positive_calendar_months":success,"validation_blocks":notes,
              "historical_predecessors":inputs,"prior_snapshot_sha256":source.snapshot_signature,"registration_sha256":file_hash(args.transition_registration),
              "upstream_source_sha256":file_hash(Path(prior.__file__)),"model_code_sha256":file_hash(Path(__file__)),"model_sha256":file_hash(fit),
              "validation_sha256":file_hash(checks),"weather_sources":source.weather_code,"previous_online_weight_last_meter":online_last,
              "formal_first_issue":formal,"formal_embargo_cutoff":deadline,
              "last_refit_meter":int(rows.target_end_utc[allowed&rows.target_power.notna()].max()),
              "first_refit_issue":int(rows.issue_utc[allowed].min()),"refit_rows":int(allowed.sum()),
              "refit_daylight_rows":int((allowed&eligible(x,config)&rows.target_power.notna().to_numpy()).sum())})
    print(clock,product,task,choice,round(means[choice],5),len(periods),flush=True)


def old_tail(args,clock,product,task,stage,branch,config):
    base=args.release/"references/prequential_tail/tail_paired.json"
    registry=args.release/"evidence/prequential_tail/selection.json"
    wanted=config["comparators"]
    if file_hash(base)!=wanted["prequential_tail_pair_audit_sha256"] or file_hash(registry)!=wanted["prequential_tail_selection_sha256"]:
        raise ValueError("Prior prequential winner does not match the frozen paired receipt")
    r=read(base)["cases"][f"{stage}/{clock}/{product}/{task}"]
    path=args.release/"evidence/prequential_tail"/clock/branch/f"gefcom_task_{task:02d}"/product/"test_predictions.csv.gz"
    digest=file_hash(path)
    if digest!=r["output_prediction_sha256"]:
        raise ValueError("Previously signed prequential winner forecast file differs")
    return pd.read_csv(path,low_memory=False),digest


def run_replay(args,clock,product,task):
    source,config=SOURCE,POLICY
    relative=Path(f"gefcom_task_{task:02d}")/product
    fit=args.output/clock/relative
    selection=args.output/"selection.json"
    card=fit/"frozen.json"
    frozen=read(card)
    matrix_lock=read(selection)
    if (len(matrix_lock)!=45 or matrix_lock[str(card.relative_to(args.output))]!=file_hash(card)
            or frozen["model_sha256"]!=file_hash(fit/"ridge.json") or frozen["validation_sha256"]!=file_hash(fit/"calendar_validation.csv")
            or frozen["model_code_sha256"]!=file_hash(Path(__file__)) or frozen["registration_sha256"]!=file_hash(args.transition_registration)):
        raise ValueError("Cloud-transition fit, registration or month selection changed")
    params=read(fit/"ridge.json")
    for stage in ("official","delay"):
        branch=prior.PRODUCTS[stage]
        full,rows,inputs,_,first=source.source_case(clock,product,task,stage)
        if first!=frozen["formal_first_issue"] or frozen["last_refit_meter"]>first-36*3600:
            raise ValueError("Refit data exceeded original first formal issue embargo")
        x=source.weather(rows,stage)
        geom,adv,trace=matrix(rows,x,config)
        by={"geometry":geom,"transition":adv}
        y=estimate(rows,x,by,trace,{n:np.asarray([params[n][c] for c in a]) for n,a in by.items()},config)
        previous,old_digest=old_tail(args,clock,product,task,stage,branch,config)
        shared=[*KEYS,"scored","observed","capacity"]
        if not all(full[k].equals(previous[k]) for k in shared) or not full.prediction.equals(previous.prequential_online_prediction):
            raise ValueError("Prior signed prequential comparator does not match current exact online forecast rows")
        keep=full.scored.to_numpy()
        prediction=y[frozen["candidate"]].to_numpy()
        full["transition_online_prediction"]=full.prediction
        full["transition_preregistered_tail_prediction"]=previous.prediction
        full["proxy_prediction"]=full.prediction
        full["point_prediction"]=full.prediction
        full.loc[keep,"proxy_prediction"]=y.geometry_half.to_numpy()
        full.loc[keep,"point_prediction"]=y.transition_half.to_numpy()
        full.loc[keep,"prediction"]=prediction
        folder=args.output/clock/branch/relative
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/"test_predictions.csv.gz"
        full.to_csv(path,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2})
        diag=folder/"transition_scale_trace.csv.gz"
        trace["transition_eligible"]=eligible(x,config)
        pd.concat([rows[KEYS],x,trace,y.add_prefix("forecast_")],axis=1).to_csv(diag,index=False,float_format="%.8f",compression="gzip")
        ss,rg=file_hash(selection),file_hash(args.transition_registration)
        save_json(folder/"test.json",{**prior.score(rows,prediction,clock),"selection_sha256":ss,"registration_sha256":rg})
        meter=prior.meter_path(args.data,task,True)
        if clock=="local":
            grade=verify_civil(folder,meter,ss,rg)
        else:
            grade=audit(args.output/clock/branch,args.data,"gefcom",task,product,truth_csv=meter)
        save_json(folder/"transition_scale_audit.json",{"output_sha256":file_hash(path),"weather_trace_sha256":file_hash(diag),
                  "signed_previous_tail_sha256":old_digest,"input_receipts":inputs,"candidate":frozen["candidate"],
                  "formal_first_issue":first,"trained_until_meter":frozen["last_refit_meter"],
                  "forecast_changed_rows":int((prediction!=rows.prediction.to_numpy()).sum())})
        print(stage,clock,product,task,grade["rmse_accuracy"],flush=True)


def run_case(item):
    args,c,p,t=item
    with threadpool_limits(limits=1):
        return run_fit(args,c,p,t) if args.phase=="fit" else run_replay(args,c,p,t)


def main():
    global SOURCE,POLICY
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("release","snapshot","registration","transition-registration","data","cfs","cfs-manifest","jma","taf","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","replay"),required=True)
    p.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    p.add_argument("--jobs",type=int,default=8)
    args=p.parse_args()
    if args.phase=="seal":
        paths=sorted(f"{c}/gefcom_task_{t:02d}/{h}/frozen.json" for c,h in CASES for t in range(1,16))
        save_json(args.output/"selection.json",{k:file_hash(args.output/k) for k in paths})
        return
    SOURCE=prior.Sources(args)
    POLICY=read(args.transition_registration)
    if tuple(POLICY["selection"]["candidate_order"])!=MODES:
        raise ValueError("Model candidates differ from preregistration")
    all_items=[(args,c,p,t) for t in args.tasks for c,p in CASES]
    with ProcessPoolExecutor(max_workers=args.jobs,mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(run_case,all_items))


if __name__=="__main__":
    main()

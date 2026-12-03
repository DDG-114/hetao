"""Independently replay GEFCom transition-scale predictions and original comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paired import CASES, EXTRA, digest, epochs, independent_taf, init_taf
from paired_audit import numeric_archive, replay_native
from check_prequential_tail import filepaths, marked, raw_meter

MODES=("online","geometry_half","geometry","transition_half","transition")
COLUMNS=("frozen","previous_tail",*MODES)
BRANCHES=(("official","official_rolling"),("delay","delay_sensitivity"))
PAIRS=(("frozen","online"),("frozen","previous_tail"),("transition_half","geometry_half"),("transition","geometry"))


def read(path):
    return json.loads(path.read_text())


def calc_months(trace, prior_end, embargo, policy):
    ready=trace.issue_utc.ge(prior_end)&trace.target_end_utc.le(embargo)
    date=pd.to_datetime(trace.issue_utc,unit="s",utc=True)
    candidates=date[ready].dt.strftime("%Y-%m").drop_duplicates().sort_values()
    answer=[]
    for name in candidates:
        start=pd.Timestamp(name,tz="UTC")
        stop=start+pd.DateOffset(months=1)
        training=ready&trace.target_end_utc.le(start.timestamp())
        validation=ready&trace.issue_utc.ge(start.timestamp())&trace.target_end_utc.le(stop.timestamp())
        previous_days=date[training].dt.date.nunique()
        these_days=date[validation].dt.date.nunique()
        if previous_days<policy["minimum_training_days"] or these_days<policy["minimum_validation_days_per_calendar_month"]:
            continue
        item={"block":name,"first_issue":int(start.timestamp()),"final_boundary":int(stop.timestamp()),
              "last_training_meter":int(trace.target_end_utc[training&trace.observed.notna()].max()),
              "first_validation_issue":int(trace.issue_utc[validation].min()),
              "last_validation_meter":int(trace.target_end_utc[validation&trace.observed.notna()].max()),
              "training_utc_days":previous_days,"validation_utc_days":these_days,
              "training_rows":int(training.sum()),"validation_rows":int(validation.sum())}
        answer.append(item)
    return ready,answer[-policy["maximum_preformal_calendar_blocks"]:]


def history(args, clock, product, task, cfg, seal):
    relative=Path(clock)/f"gefcom_task_{task:02d}"/product
    local=args.run/relative
    frozen=read(local/"frozen.json")
    if (digest(local/"frozen.json")!=seal[str(relative/"frozen.json")] or digest(local/"ridge.json")!=frozen["model_sha256"]
            or digest(local/"calendar_validation.csv")!=frozen["validation_sha256"] or frozen["registration_sha256"]!=digest(args.reg)
            or frozen["prior_snapshot_sha256"]!=digest(args.snapshot) or frozen["model_code_sha256"]!=digest(args.model_source)):
        raise ValueError("Model fit differs from its locked calendar selection")
    old_fit=read(args.release/"evidence/prequential_tail"/relative/"frozen.json")
    if (frozen["historical_predecessors"]!=old_fit["historical_predecessors"] or frozen["previous_online_weight_last_meter"]!=old_fit["history_old_online_weight_last_meter"]
            or frozen["formal_first_issue"]!=old_fit["formal_first_issue_utc"] or frozen["formal_embargo_cutoff"]!=old_fit["history_embargo_utc"]):
        raise ValueError("Historical weather/error receipts differ from independently verified earlier online forecast archive")
    base,_,trace=filepaths(args.release,clock,product,task)
    history_path=base/"test_predictions.csv.gz"
    if digest(history_path)!=frozen["historical_predecessors"]["online_forecast"] or digest(trace/"validation.csv.gz")!=frozen["historical_predecessors"]["online_weight_val"]:
        raise ValueError("Original forecast ancestry of out-of-time training changed")
    val=pd.read_csv(trace/"validation.csv.gz")
    before=int(val.loc[val.truth.notna(),"target_end_utc"].max())
    if before!=frozen["previous_online_weight_last_meter"]:
        raise ValueError("Prior model could have used one of its current training targets")
    trace=marked(pd.read_csv(history_path,low_memory=False))
    meter=args.data/f"gefcom2014_solar/Solar/Task {task}/train{task}.csv"
    if digest(meter)!=frozen["historical_predecessors"]["raw_meter"] or not np.allclose(raw_meter(meter,trace),trace.observed,rtol=0,atol=1e-7,equal_nan=True):
        raise ValueError("Historical conditioning altered original observed power labels")
    allowed,periods=calc_months(trace,before,frozen["formal_embargo_cutoff"],cfg["historical_eligibility"])
    if (periods!=frozen["validation_blocks"] or int(allowed.sum())!=frozen["refit_rows"]
            or trace.target_end_utc[allowed&trace.observed.notna()].max()!=frozen["last_refit_meter"]
            or trace.issue_utc[allowed].min()!=frozen["first_refit_issue"]):
        raise ValueError("Prequential calendar intervals do not match exact completed meter chronology")
    gains=pd.read_csv(local/"calendar_validation.csv")
    if len(gains)!=len(periods)*len(MODES):
        raise ValueError("Missing one planned calendar validation comparison")
    mean={m:0. for m in MODES}
    wins={m:0 for m in MODES}
    chosen="online"
    if len(periods)>=cfg["historical_eligibility"]["minimum_preformal_calendar_blocks"]:
        m=gains.pivot(index="calendar_block",columns="candidate",values="rmse_accuracy")
        for key in MODES[1:]:
            pair=m[key]-m.online
            mean[key]=float(pair.mean())
            wins[key]=int(pair.gt(0.).sum())
        considered=[k for k in MODES[1:] if mean[k]>=cfg["selection"]["required_mean_gain_pp"] and wins[k]>len(periods)//2]
        if considered:
            chosen=max(considered,key=mean.get)
    if (frozen["candidate"]!=chosen or frozen["positive_calendar_months"]!=wins
            or not np.allclose([mean[k] for k in MODES],[frozen["validation_gain_pp"][k] for k in MODES],atol=2e-13,rtol=0)):
        raise ValueError("Candidate changed after seeing an original contest month")
    return frozen, read(local/"ridge.json")


def reconstruct(info, cfg):
    policy=cfg["weather"]
    sky=cfg["scale"]
    scale=info.point_clear.clip(sky["scale_floor"],1.1).to_numpy()
    level=np.clip(info.forecast_online.to_numpy()/scale,0,1.4)-sky["forecast_fraction_center"]
    elevation=info.point_elevation.to_numpy()
    observed_request=(info.target_end_utc-info.issue_utc).to_numpy()/3600
    lead=np.digitize(observed_request,policy["lead_hour_edges"])
    solar=np.digitize(elevation,sky["solar_elevation_edges"])
    stamp=pd.DatetimeIndex(pd.to_datetime(info.target_start_utc,unit="s",utc=True))
    early=np.sin(2*np.pi*(stamp.hour+.5-policy["solar_noon_utc_hour"])/24)<0
    common={"intercept":np.ones(len(info)),"amplitude":level,"elevation":elevation-.5,"rising":early.astype(float),
            "amplitude_elevation":level*(elevation-.5),"annual_sin":np.sin(2*np.pi*stamp.dayofyear.to_numpy(dtype=float)/365.25),
            "annual_cos":np.cos(2*np.pi*stamp.dayofyear.to_numpy(dtype=float)/365.25)}
    for j in (2,3):
        common[f"station_{j}"]=info.zone.eq(j).to_numpy(dtype=float)
    for j in (1,2,3):
        common[f"solar_{j}"]=np.asarray(solar==j,dtype=float)
        common[f"lead_{j}"]=np.asarray(lead==j,dtype=float)
        common[f"amplitude_lead_{j}"]=level*(lead==j)
    transmission=info[["cfs_transmission","jma_transmission"]].mean(axis=1)
    revision=info[["cfs_revision","jma_revision"]].mean(axis=1)
    difference=(info.cfs_transmission-info.jma_transmission).abs()
    cloud=np.digitize(transmission,policy["transmission_regime_edges"])
    cloud[transmission.isna()]=3
    shift=np.select([revision.isna(),revision<=-policy["transition_absolute_revision"],revision>=policy["transition_absolute_revision"]],[3,1,2],default=0)
    gap=np.select([difference.isna(),difference>=policy["disagreement_absolute"]],[2,1],default=0)
    context={"weather_projection":(transmission-.7).fillna(0).to_numpy(),"weather_revision":revision.fillna(0).to_numpy(),
             "weather_taf_cloud":(info.taf_cloud-.6).fillna(0).to_numpy(),"weather_taf_rain":info.taf_rain.fillna(0).to_numpy()}
    interact={}
    for label,categories in (("cloud",cloud),("shift",shift),("gap",gap)):
        for i in range(1,3 if label=="gap" else 4):
            flag=np.asarray(categories==i,dtype=float)
            context[f"weather_{label}_{i}"]=flag
            interact[f"interaction_amplitude_{label}_{i}"]=level*flag
            interact[f"interaction_late_{label}_{i}"]=flag*(lead>=2)
    for label,values in (("cloud_level",cloud),("revision_state",shift),("disagreement_state",gap),("lead_bucket",lead),("solar_bucket",solar)):
        if not np.array_equal(info["transition_"+label],values):
            raise ValueError(f"Original operational cloud or lead state differs: {label}")
    return {"geometry":common,"transition":common|context|interact},scale


def case(args,cfg,formal_evidence,weather_archive,taf,fold,stage,branch,clock,product,task):
    frozen,models=fold
    rel=Path(clock)/branch/f"gefcom_task_{task:02d}"/product
    baseline=args.release/"evidence/online_bias"/rel/"test_predictions.csv.gz"
    oldtail=args.release/"evidence/prequential_tail"/rel/"test_predictions.csv.gz"
    path=args.run/rel
    forecast=path/"test_predictions.csv.gz"
    evidence=read(path/"transition_scale_audit.json")
    tail_receipt=formal_evidence[f"{stage}/{clock}/{product}/{task}"]
    if (digest(forecast)!=evidence["output_sha256"] or digest(baseline)!=tail_receipt["original_online_sha256"]
            or digest(oldtail)!=tail_receipt["output_prediction_sha256"]):
        raise ValueError("Published forecast family or one of its exact comparators changed")
    online,previous,new=[pd.read_csv(f,low_memory=False) for f in (baseline,oldtail,forecast)]
    common=set(online)-{"prediction","point_prediction","proxy_prediction"}
    if (any(not online[k].equals(new[k]) for k in common) or not online.prediction.equals(new.transition_online_prediction)
            or not previous.prediction.equals(new.transition_preregistered_tail_prediction)
            or not online.loc[~online.scored,"prediction"].equals(new.loc[~new.scored,"prediction"])):
        raise ValueError("Forecast, raw target calendar, or exact online and tail comparator changed on matched rows")
    a,b,c=[marked(x) for x in (online,previous,new)]
    side=path/"transition_scale_trace.csv.gz"
    if digest(side)!=evidence["weather_trace_sha256"]:
        raise ValueError("Issued trace differs from archive receipt")
    x=pd.read_csv(side)
    if not all(x[k].equals(c[k]) for k in ("zone","issue_utc","target_start_utc","target_end_utc","step")):
        raise ValueError("Weather trace shifted original forecast targets")
    true_begin=int(epochs(online.issue_utc).min())
    if true_begin!=frozen["formal_first_issue"] or frozen["last_refit_meter"]>true_begin-36*3600:
        raise ValueError("Last refit overlaps actual first forecast embargo")
    issue,start,end=[c[k].to_numpy(dtype=np.int64) for k in ("issue_utc","target_start_utc","target_end_utc")]
    native=online.loc[online.scored].reset_index(drop=True)
    wx=x.rename(columns={"cfs_transmission":"band_window_transmission","jma_transmission":"point_transmission"})
    replay_native(native,wx,*weather_archive,issue,start)
    old=native.copy()
    old["interval_current_cycle_utc"]=old.interval_prior_cycle_utc
    old["point_cycle_utc"]=old.point_old_cycle_utc
    old["point_received_utc"]=old.point_old_received_utc
    paired=wx[["band_window_transmission","point_transmission"]].notna().all(axis=1).to_numpy()
    back=pd.DataFrame({"band_window_transmission":wx.band_window_transmission-x.cfs_revision,"point_transmission":wx.point_transmission-x.jma_revision})
    replay_native(old.loc[paired].reset_index(drop=True),back.loc[paired].reset_index(drop=True),*weather_archive,issue[paired]-21600,start[paired])
    lag=cfg["clock"]["sensitivity_taf_minutes" if stage=="delay" else "primary_taf_minutes"]
    bulletin=np.column_stack([*[epochs(c[k]) for k in EXTRA["taf"][:-1]],c[EXTRA["taf"][-1]]])
    if not np.array_equal(bulletin,independent_taf(issue,start,end,lag,taf)):
        raise ValueError("Corrected output used incorrectly timed airport forecasts")
    last=epochs(c.online_bias_meter_until_utc)
    if ((last>=0)&(last+3600*(stage=="delay")>issue)).any():
        raise ValueError("Prior meter issue chronology changed")
    basis,scale=reconstruct(x,cfg)
    support=(x.point_clear.ge(cfg["scale"]["daylight_minimum"])&x.point_elevation.gt(0)&wx[["band_window_transmission","point_transmission"]].notna().any(axis=1)).to_numpy()
    if not np.array_equal(support,x.transition_eligible):
        raise ValueError("Cloud-state fallback does not match original weather availability")
    values=a.prediction.to_numpy()
    cap=cfg["scale"]["power_correction_bound"]
    for name,features in basis.items():
        coeffs=models[name]
        if set(features)!=set(coeffs):
            raise ValueError("Missing a registered feature basis coefficient")
        correct=np.clip(scale*sum(coeffs[k]*v for k,v in features.items()),-cap,cap)
        y=np.where(support,(values+correct).clip(-.02,1.1),values)
        if not np.allclose(y,x["forecast_"+name],rtol=0,atol=3.5e-8) or not np.allclose((values+y)/2,x["forecast_"+name+"_half"],rtol=0,atol=2.5e-8):
            raise ValueError("One-stage residual coefficient trace fails independent prediction algebra")
    if not c.prediction.equals(x["forecast_"+frozen["candidate"]]) or not a.prediction.equals(x.forecast_online):
        raise ValueError("Final projection differs from the calendar-validation-selected candidate")
    observed=c.observed.notna().to_numpy()
    powers=np.column_stack([c.prediction,b.prediction,*[x["forecast_"+k] for k in MODES]])
    error=(powers-c.observed.to_numpy()[:,None])**2
    stamp=pd.DatetimeIndex(pd.to_datetime(start,unit="s",utc=True)).tz_convert("Australia/Sydney" if clock=="local" else "UTC")
    changed_state=x.transition_revision_state.isin([1,2]).to_numpy()
    scopes={"official_all":observed,"daylight_native":observed&support,"cloud_transition":observed&support&changed_state}
    rows=[]
    for name,mask in scopes.items():
        g=pd.DataFrame(error[mask],columns=COLUMNS).assign(zone=c.zone[mask].to_numpy(),month=stamp[mask].strftime("%Y-%m")).groupby(["zone","month"])
        grade=100*(1-np.sqrt(g.mean()))
        grade["points"]=g.size()
        if name=="official_all" and abs(grade.frozen.groupby("zone").mean().mean()-read(path/"audit.json")["rmse_accuracy"])>1e-5:
            raise ValueError("Original raw official grade differs from literal pointwise reconstruction")
        rows.extend(grade.reset_index().assign(stage=stage,clock=clock,product=product,task=task,scope=name).to_dict("records"))
    proof={"exact_online_sha256":digest(baseline),"exact_prior_tail_sha256":digest(oldtail),"forecast_sha256":digest(forecast),
           "weather_trace_sha256":digest(side),"unchanged_truth_and_masks":True,"scored_observed":int(observed.sum()),"state_scored":int((support&observed).sum())}
    return f"{stage}/{clock}/{product}/{task}",proof,rows


def aggregate(table):
    draw=(np.random.default_rng(114).integers(0,15,(10000,5,1))+np.arange(3))%15
    draw=draw.reshape(10000,15)
    result=[]
    for (stage,clock,product,scope),group in table.groupby(["stage","clock","product","scope"],sort=False):
        v=group.groupby(["task","zone"])[list(COLUMNS)].mean().groupby("task").mean()
        record={"stage":stage,"clock":clock,"product":product,"scope":scope,"points":int(group.points.sum()),"months":len(v),
                "score":v.mean().to_dict(),"months_at_95":int(v.frozen.ge(95).sum()),"paired":{}}
        for a,b in PAIRS:
            d=v[a]-v[b]
            ds=d.reindex(range(1,16)).to_numpy()[draw]
            ds=ds[np.isfinite(ds).any(1)]
            record["paired"][a+"_minus_"+b]={"delta_pp":float(d.mean()),"month_wins":int(d.gt(0).sum()),
                 "95pct_circular_3month_block":np.quantile(np.nanmean(ds,axis=1),[.025,.975]).tolist() if len(d)>=6 else None}
        result.append(record)
    return result


def main(args):
    if (args.run.parent/"run.exit").read_text().strip()!="0":
        raise ValueError("Formal transition run not yet complete")
    cfg=read(args.reg)
    seals=read(args.run/"selection.json")
    if len(seals)!=45:
        raise ValueError("Missing original 45 clock and period fits")
    keys=[(c,p,t) for c,p in CASES for t in range(1,16)]
    fits={k:history(args,*k,cfg,seals) for k in keys}
    witnessed=args.release/"references/prequential_tail/tail_paired.json"
    if digest(witnessed)!=cfg["comparators"]["prequential_tail_pair_audit_sha256"]:
        raise ValueError("Exact frozen prior tail forecast digest anchor differs")
    formal=read(witnessed)["cases"]
    source=next(iter(fits.values()))[0]["weather_sources"]
    wx=(numeric_archive(args.cfs,source["cfs_archive"]),numeric_archive(args.jma,source["jma_archive"]))
    taf=init_taf(args.taf)
    items=[(args,cfg,formal,wx,taf,fits[c,p,t],s,b,c,p,t) for s,b in BRANCHES for c,p,t in keys]
    found,rows={},[]
    with ThreadPoolExecutor(max_workers=6) as workers:
        for k,proof,v in workers.map(lambda x:case(*x),items):
            found[k]=proof
            rows.extend(v)
            if len(found)%15==0:
                print(k,len(found),flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(rows)
    csv=args.output/"transition_station_months.csv"
    table.to_csv(csv,index=False,float_format="%.8f")
    selected={f"{c}/{p}":dict(Counter(v[0]["candidate"] for (clock,product,_),v in fits.items() if (clock,product)==(c,p))) for c,p in CASES}
    report={"history_verified":len(fits),"formal_verified":len(found),"source_snapshot_sha256":digest(args.snapshot),
            "frozen_selection_sha256":digest(args.run/"selection.json"),"previous_tail_audit_sha256":digest(witnessed),"registration_sha256":digest(args.reg),
            "station_month_sha256":digest(csv),"candidate_counts":selected,"cases":found,"results":aggregate(table)}
    (args.output/"transition_paired.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("release","snapshot","run","data","reg","model-source","cfs","jma","taf","output"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())

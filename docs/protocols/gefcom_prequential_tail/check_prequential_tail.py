"""Independently verify out-of-sample labels, archive clocks, and tail calibration."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax

from paired import CASES, EXTRA, digest, epochs, independent_taf, init_taf
from paired_audit import numeric_archive, replay_native

STAGES = (("official","official_rolling"),("delay","delay_sensitivity"))
KEYS = ("zone","issue_utc","target_start_utc","target_end_utc","step")
PROB = ("overforecast","ordinary","underforecast")
SCORES = ("frozen","online","direct","raw_mixture","calibrated_mixture","online_half_direct","online_half_calibrated")
PAIRS = (("frozen","online"),("direct","online"),("raw_mixture","direct"),("calibrated_mixture","raw_mixture"))


def read(path):
    return json.loads(path.read_text())


def filepaths(root,clock,product,task,branch=""):
    rel=Path(clock)/f"gefcom_task_{task:02d}"/product
    outputs=Path(clock)/branch/f"gefcom_task_{task:02d}"/product
    return (root/"evidence/online_bias"/outputs,root/"evidence/canberra_taf"/rel,
            root/"references/online_bias/trace"/rel)


def marked(frame):
    selected=frame.loc[frame.scored].copy().reset_index(drop=True)
    for k in KEYS[1:4]:
        selected[k]=epochs(selected[k])
    return selected


def raw_meter(path,frame):
    data=pd.read_csv(path,usecols=["ZONEID","TIMESTAMP","POWER"])
    end=pd.to_datetime(data.TIMESTAMP,format="%Y%m%d %H:%M",utc=True).astype("datetime64[s, UTC]").astype("int64")
    key=pd.MultiIndex.from_arrays([data.ZONEID,end])
    q=pd.Series(data.POWER.to_numpy(),index=key)
    index=pd.MultiIndex.from_frame(frame[["zone","target_end_utc"]])
    return q.reindex(index).to_numpy()


def history_partition(rows,spec,clock,product,task,previous_meter):
    first_utc=pd.Timestamp(spec["archive"]["official_first_month"],tz="UTC")+pd.DateOffset(months=task-1)
    if clock=="local":
        first_local=first_utc.tz_convert("Australia/Sydney")
        following_date=(first_local.date()+pd.Timedelta(days=int(first_local.time().hour>0)))
        first_utc=pd.Timestamp(following_date).tz_localize("Australia/Sydney")
    first=int(first_utc.timestamp())-3600*(product=="d1")
    issue,end=rows.issue_utc.to_numpy(),rows.target_end_utc.to_numpy()
    embargo=first-36*3600
    clean=(issue>=previous_meter)&(end<=embargo)
    days=sorted(set(issue[clean]//86400))
    fit_boundary=days[int(.55*len(days))]*86400
    calibration_boundary=days[int(.75*len(days))]*86400
    masks=(clean&(end<=fit_boundary),clean&(issue>=fit_boundary)&(end<=calibration_boundary),clean&(issue>=calibration_boundary))
    return (first,embargo,fit_boundary,calibration_boundary),masks


def split_events(power,estimate,point_clear,cfg):
    s=cfg["scale"]
    normalizer=np.maximum(point_clear,s["denominator_floor"]).clip(max=1.1)
    criterion=np.maximum(s["severity_capacity_floor"],s["severity_clear_fraction"]*normalizer)
    amount=power-estimate
    event=np.zeros(len(amount),dtype=np.int8)
    event[amount<=-criterion]=-1
    event[amount>=criterion]=1
    return event,normalizer,criterion/normalizer


def filesigned(path,release,snapshot):
    h=digest(path)
    if snapshot.get(str(path.relative_to(release)))!=h:
        raise ValueError(f"Original published forecast file no longer matches its signed snapshot: {path.name}")
    return h


def check_history(args,clock,product,task,spec,snapshot,seal):
    batch=args.run/clock/f"gefcom_task_{task:02d}"/product
    card=batch/"frozen.json"
    f=read(card)
    key=str(card.relative_to(args.run))
    if (seal[key]!=digest(card) or digest(batch/"model.joblib")!=f["model_sha256"]
            or digest(batch/"selection_candidates.csv")!=f["validation_sha256"] or digest(args.snapshot)!=f["archive_snapshot_sha256"]
            or digest(args.reg)!=f["registration_sha256"] or digest(args.model_source)!=f["source_code_sha256"]):
        raise ValueError("Published prequential model selection was changed")
    online,canberra,trace=filepaths(args.release,clock,product,task)
    evidence=f["historical_predecessors"]
    for name,path in (("online_frozen",online/"frozen.json"),("canberra_frozen",canberra/"frozen.json"),
                      ("online_weight_val",trace/"validation.csv.gz"),("online_weight_receipt",trace/"validation.json"),
                      ("canberra_forecast",canberra/"test_predictions.csv.gz"),("online_forecast",online/"test_predictions.csv.gz"),
                      ("trace",trace/"history.csv.gz"),("trace_receipt",trace/"history.json"),("online_audit",online/"online_bias_audit.json")):
        if filesigned(path,args.release,snapshot)!=evidence[name]:
            raise ValueError("Original upstream digest does not match fitted prequential labels")
    valid=pd.read_csv(trace/"validation.csv.gz")
    safety=read(canberra/"frozen.json")["train_until_utc"]
    if (valid.issue_utc<safety).any():
        raise ValueError("Predecessor validation was itself in-sample")
    prior_latest=int(valid.loc[valid.truth.notna(),"target_end_utc"].max())
    first_online=read(online/"frozen.json")
    if (first_online["inputs"]["validation_predictions"]!=evidence["online_weight_val"]
            or first_online["inputs"]["incumbent"]!=evidence["canberra_frozen"]
            or prior_latest!=f["history_old_online_weight_last_meter"]):
        raise ValueError("Online predecessor weight not selected before modeled signed residuals")
    previously=marked(pd.read_csv(online/"test_predictions.csv.gz",low_memory=False))
    sky=pd.read_csv(trace/"history.csv.gz")
    power_path=args.data/f"gefcom2014_solar/Solar/Task {task}/train{task}.csv"
    power=raw_meter(power_path,previously)
    if not all(previously[k].equals(sky[k]) for k in KEYS) or not np.allclose(power,previously.observed,equal_nan=True,rtol=0,atol=1e-7) or digest(power_path)!=evidence["raw_meter"]:
        raise ValueError("Archived prediction labels do not match original UTC end-interval measurements")
    if not np.allclose(previously.baseline_prediction,sky.prediction,rtol=0,atol=5.01e-9):
        raise ValueError("Historical anchor no longer corresponds to the frozen Canberra forecast")
    previous=f["history_old_online_weight_last_meter"]
    cut,train_stages=history_partition(previously,spec,clock,product,task,previous)
    got=[f[k] for k in ("formal_first_issue_utc","history_embargo_utc","calibration_start_utc","selection_start_utc")]
    if list(cut)!=got:
        raise ValueError("Selection embargo or historical cutoffs do not independently reproduce")
    selected=np.column_stack(train_stages)
    times=previously.issue_utc.to_numpy()
    if ((selected.sum(axis=1)>1).any() or (selected.any(axis=1)&(times<prior_latest)).any()):
        raise ValueError("Training or calibration used a prediction within the frozen incumbent's fit or selection period")
    model=joblib.load(batch/"model.joblib")
    errors,_,_=split_events(power,previously.prediction.to_numpy(),sky.point_clear.to_numpy(),spec)
    for stage,mask in zip(("train","calibration","selection"),train_stages):
        receipt=f["fit_summary"][stage]
        label=mask & np.isfinite(power)
        if (int(mask.sum())!=receipt["rows"] or int(times[mask].min())!=receipt["first_issue"]
                or int(previously.target_end_utc[label].max())!=receipt["last_meter"]):
            raise ValueError("Fitted period or first issue is not reproducibly prequential")
        if receipt["last_meter"]>cut[1]:
            raise ValueError("Held-out formal weather could overlap a training label")
        pure_day=label&sky.point_clear.ge(spec["scale"]["daylight_minimum"]).to_numpy()
        if receipt["eligible_daylight"]>pure_day.sum():
            raise ValueError("Daytime training count exceeds power observations that could enter")
        presence=np.bincount(errors[pure_day]+1,minlength=3)
        if any(a>b for a,b in zip(receipt["daylight_events"],presence)):
            raise ValueError("Fitted events exceed authentic observed extreme counts")
    counts=np.asarray(f["fit_summary"]["train"]["daylight_events"])
    if not np.array_equal(model["train_counts"],counts) or not np.allclose(model["prior"],(counts+1)/(counts.sum()+3),atol=1e-15,rtol=0):
        raise ValueError("Stored prior not generated by original out-of-sample training events")
    expected_support=counts.min()>=spec["minimum_fit_class_count"]
    if bool(model["active"])!=expected_support:
        raise ValueError("Fit fallback support policy changed")
    actual=pd.read_csv(batch/"selection_candidates.csv")
    best=actual.iloc[actual.rmse_accuracy.argmax()]
    if (f["fit_summary"]["selection"]["eligible_daylight"]<spec["minimum_selection_daylight"]
            or best.rmse_accuracy-actual.iloc[0].rmse_accuracy<spec["minimum_selection_benefit_pp"]):
        best=actual.iloc[0]
    if f["candidate"]!=best.candidate:
        raise ValueError("Held-out choice does not follow pre-formal score and benefit")
    return f,model


def calibration(raw,model):
    if model["cal_mode"] in ("no_fit","none"):
        return raw
    lp=np.log(np.maximum(raw,1e-7))
    lp-=lp.mean(axis=1)[:,None]
    if model["cal_mode"]=="multinomial":
        return model["adjust"].predict_proba(lp)
    return softmax(lp+model["adjust"],axis=1)


def check_case(args,snapshot,cfg,prob_source,weather_source,case,stage,branch,clock,product,task):
    f,model=case
    old,_,_=filepaths(args.release,clock,product,task,branch)
    new=args.run/clock/branch/f"gefcom_task_{task:02d}"/product
    old_product=old/"test_predictions.csv.gz"
    output=new/"test_predictions.csv.gz"
    trace_path=new/"prequential_tail_trace.csv.gz"
    prior,new_full=(pd.read_csv(p,low_memory=False) for p in (old_product,output))
    audited=read(new/"prequential_tail_audit.json")
    if (filesigned(old_product,args.release,snapshot)!=audited["input_receipts"]["online_forecast"]
            or digest(output)!=audited["forecast_sha256"] or digest(trace_path)!=audited["trace_sha256"]):
        raise ValueError("Formal forecast or probability trace differs from its audit")
    individual=marked(new_full)
    earlier=marked(prior)
    raw_columns=set(prior)-{"prediction","point_prediction","proxy_prediction"}
    if (not all(prior[k].equals(new_full[k]) for k in raw_columns) or not prior.prediction.equals(new_full.prequential_online_prediction)
            or not prior.loc[~prior.scored,"prediction"].equals(new_full.loc[~prior.scored,"prediction"])):
        raise ValueError("Formal pointwise comparison to exact online bias failed")
    trace=pd.read_csv(trace_path)
    if not all(trace[k].equals(individual[k]) for k in KEYS) or int(epochs(prior.issue_utc).min())!=f["formal_first_issue_utc"]:
        raise ValueError("New as-issued weather trace or civil first-issue clock differs from the original")
    if f["fit_summary"]["selection"]["last_meter"]>f["formal_first_issue_utc"]-36*3600:
        raise ValueError("A training label violated formal 36-hour embargo")
    issue,start,end=[individual[k].to_numpy(dtype=np.int64) for k in KEYS[1:4]]
    native_rows=prior.loc[prior.scored].reset_index(drop=True)
    weather=trace.rename(columns={"cfs_transmission":"band_window_transmission","jma_transmission":"point_transmission"})
    replay_native(native_rows,weather,*weather_source,issue,start)
    old_native=native_rows.copy()
    old_native["interval_current_cycle_utc"]=old_native.interval_prior_cycle_utc
    old_native["point_cycle_utc"]=old_native.point_old_cycle_utc
    old_native["point_received_utc"]=old_native.point_old_received_utc
    previous_numeric=weather.copy()
    previous_numeric["band_window_transmission"]-=trace.cfs_revision
    previous_numeric["point_transmission"]-=trace.jma_revision
    no_current_cfs=weather.band_window_transmission.isna()
    no_current_jma=weather.point_transmission.isna()
    # A previous value is not identifiable from a revision with no current value.
    # Check each original previous cycle independently when both transmission fields permit recovery.
    complete=~no_current_cfs&~no_current_jma
    replay_native(old_native.loc[complete].reset_index(drop=True),previous_numeric.loc[complete].reset_index(drop=True),*weather_source,issue[complete]-21600,start[complete])
    lag=cfg["clock"]["delay_taf_minutes" if stage=="delay" else "primary_taf_minutes"]
    taf_slots=np.column_stack([*[epochs(individual[k]) for k in EXTRA["taf"][:-1]],individual[EXTRA["taf"][-1]]])
    if not np.array_equal(taf_slots,independent_taf(issue,start,end,lag,prob_source)):
        raise ValueError("Forecast features used a different original TAF issue or validity window")
    last_meter=epochs(individual.online_bias_meter_until_utc)
    ago=60*(cfg["clock"]["delay_meter_minutes"] if stage=="delay" else cfg["clock"]["primary_meter_minutes"])
    if ((last_meter>=0)&(last_meter+ago>issue)).any():
        raise ValueError("Matched old bias model consumed a not-yet-available meter observation")
    eligible=(trace.point_clear.ge(cfg["scale"]["daylight_minimum"]) & trace[["cfs_transmission","jma_transmission"]].notna().any(axis=1)).to_numpy()
    active=eligible&model["active"]
    if not np.array_equal(trace.weather_daylight,eligible) or not np.array_equal(trace.tail_enabled,active):
        raise ValueError("Weather fallback was selected using future labels")
    probability=np.column_stack([trace["raw_"+k] for k in PROB])
    adjusted=np.column_stack([trace["calibrated_"+k] for k in PROB])
    means=np.column_stack([trace["conditional_"+k] for k in PROB])
    if (not ((probability>=0)&(probability<=1)&(adjusted>=0)&(adjusted<=1)).all() or not np.allclose(probability.sum(1),1,rtol=0,atol=1.6e-8)
            or not np.allclose(adjusted.sum(1),1,rtol=0,atol=1.6e-8) or not np.allclose(adjusted[~active],probability[~active],rtol=0,atol=5e-9)):
        raise ValueError("Archive probability vectors are invalid")
    if active.any() and not np.allclose(calibration(probability[active],model),adjusted[active],rtol=0,atol=3e-6):
        raise ValueError("Formal forecast probability calibration exceeds serialization tolerance")
    truth,normalize,barrier=split_events(individual.observed.to_numpy(),earlier.prediction.to_numpy(),trace.point_clear.to_numpy(),cfg)
    if (not np.allclose(normalize,trace.scale,atol=5.1e-9,rtol=0) or not np.allclose(barrier,trace.severe_barrier,atol=2.2e-8,rtol=0)
            or not np.all((means[active,0]<=-barrier[active]+2e-8)&(np.abs(means[active,1])<=barrier[active]+2e-8)&(means[active,2]>=barrier[active]-2e-8))):
        raise ValueError("Physical signed-tail bounds inconsistency")
    base=earlier.prediction.to_numpy()
    take=cfg["scale"]["maximum_output_shift"]
    for tag,p in (("raw_mixture",probability),("calibrated_mixture",adjusted)):
        expect=np.where(active,(base+np.clip(normalize*(p*means).sum(1),-take,take)).clip(-.02,1.1),base)
        if not np.allclose(expect,trace["forecast_"+tag],rtol=0,atol=2e-8):
            raise ValueError("Actual candidate does not equal signed forecast expectation")
    if (not np.array_equal(individual.prediction,trace["forecast_"+f["candidate"]]) or not individual.proxy_prediction.equals(trace.forecast_direct)
            or not individual.point_prediction.equals(trace.forecast_calibrated_mixture) or not earlier.prediction.equals(trace.forecast_online)):
        raise ValueError("Validated candidate does not reconstruct serialized full forecast")
    if any(not np.array_equal(trace["forecast_"+c][~active],base[~active]) for c in SCORES[1:]):
        raise ValueError("New method changed forecast outside weather and historical-support conditions")
    observed=np.isfinite(individual.observed)
    day=eligible&observed
    onehot=truth[day,None]==np.asarray([-1,0,1])
    statistics={"rows":int(day.sum()),"eligible_scored":int((active&observed).sum()),"class_counts":onehot.sum(0).tolist(),
                "raw_probability_sums":probability[day].sum(0).tolist(),"calibrated_probability_sums":adjusted[day].sum(0).tolist(),
                "brier_raw_sse":float(np.square(probability[day]-onehot).sum()),"brier_calibrated_sse":float(np.square(adjusted[day]-onehot).sum()),
                "brier_prior_sse":float(np.square(np.asarray(f["train_priors"])-onehot).sum())}
    y=np.column_stack([individual.prediction,*[trace["forecast_"+key] for key in SCORES[1:]]])
    errors=(y-individual.observed.to_numpy()[:,None])**2
    month=pd.to_datetime(start,unit="s",utc=True).tz_convert("Australia/Sydney" if clock=="local" else "UTC").strftime("%Y-%m")
    groups=[]
    for scope,mask in (("official_all",observed),("daylight",day),("severe_overforecast",day&(truth==-1)),("severe_underforecast",day&(truth==1))):
        g=pd.DataFrame(errors[mask],columns=SCORES).assign(zone=individual.zone[mask].to_numpy(),month=month[mask]).groupby(["zone","month"])
        grade=100*(1-np.sqrt(g.mean()))
        grade["points"]=g.size()
        if scope=="official_all" and abs(grade.frozen.groupby("zone").mean().mean()-read(new/"audit.json")["rmse_accuracy"])>1e-5:
            raise ValueError("Original observed station/month scoring mismatch")
        groups.extend(grade.reset_index().assign(clock=clock,product=product,stage=stage,task=task,scope=scope).to_dict("records"))
    proof={"stage":stage,"clock":clock,"product":product,"task":task,"scored_observed":int(observed.sum()),
           "original_online_sha256":digest(old_product),"output_prediction_sha256":digest(output),"weather_probability_trace_sha256":digest(trace_path),
           "changed_observed":int((individual.prediction.ne(earlier.prediction)&observed).sum()),"probability_diagnostics":statistics}
    return f"{stage}/{clock}/{product}/{task}",proof,groups


def aggregate(table,evidence):
    draws=(np.random.default_rng(114).integers(0,15,(10000,5,1))+np.arange(3))%15
    draws=draws.reshape(10000,15)
    results=[]
    for (stage,clock,product,scope),group in table.groupby(["stage","clock","product","scope"],sort=False):
        monthly=group.groupby(["task","zone"])[list(SCORES)].mean().groupby("task").mean()
        record={"stage":stage,"clock":clock,"product":product,"scope":scope,"points":int(group.points.sum()),"months":len(monthly),
                "hit_95":int(monthly.frozen.ge(95).sum()),"scores":monthly.mean().to_dict(),"pairs":{}}
        for lhs,rhs in PAIRS:
            delta=monthly[lhs]-monthly[rhs]
            draws_by=delta.reindex(range(1,16)).to_numpy()[draws]
            included=draws_by[np.isfinite(draws_by).any(1)]
            ci=np.quantile(np.nanmean(included,axis=1),[.025,.975]).tolist() if len(delta)>=6 else None
            record["pairs"][lhs+"_minus_"+rhs]={"delta_pp":float(delta.mean()),"month_wins":int(delta.gt(0).sum()),"95pct_circular_3month_block":ci}
        if scope=="daylight":
            rows=[p["probability_diagnostics"] for p in evidence.values() if (p["stage"],p["clock"],p["product"])==(stage,clock,product)]
            denom=sum(row["rows"] for row in rows)
            probability={key:(np.sum([row[key] for row in rows],axis=0)/denom).tolist() for key in
                         ("class_counts","raw_probability_sums","calibrated_probability_sums","brier_raw_sse","brier_calibrated_sse","brier_prior_sse")}
            probability["calibrated_brier_skill_vs_train_climatology"]=1.-probability["brier_calibrated_sse"]/probability["brier_prior_sse"]
            record["probability"]=probability
        results.append(record)
    return results


def main(args):
    if (args.run.parent/"run.exit").read_text().strip()!="0":
        raise ValueError("Need terminal operational outputs")
    config=read(args.reg)
    snapshot=dict(row.split("  ",1)[::-1] for row in args.snapshot.read_text().splitlines())
    seal=read(args.run/"selection.json")
    if len(seal)!=45:
        raise ValueError("Missing original validation case")
    keys=[(c,p,t) for c,p in CASES for t in range(1,16)]
    cases={k:check_history(args,*k,config,snapshot,seal) for k in keys}
    sources=next(iter(cases.values()))[0]["weather_sources"]
    weather=(numeric_archive(args.cfs,sources["cfs_archive"]),numeric_archive(args.jma,sources["jma_archive"]))
    taf=init_taf(args.taf)
    all_work=[(args,snapshot,config,taf,weather,cases[c,p,t],s,b,c,p,t) for s,b in STAGES for c,p,t in keys]
    evidence,records={},[]
    with ThreadPoolExecutor(max_workers=6) as workers:
        for key,meta,rows in workers.map(lambda params:check_case(*params),all_work):
            evidence[key]=meta
            records.extend(rows)
            if len(evidence)%15==0:
                print(key,len(evidence),flush=True)
    chosen={f"{c}/{p}":dict(Counter(x[0]["candidate"] for (clock,product,_),x in cases.items() if (clock,product)==(c,p))) for c,p in CASES}
    args.output.mkdir(exist_ok=True,parents=True)
    table=pd.DataFrame(records)
    csv=args.output/"tail_station_months.csv"
    table.to_csv(csv,index=False,float_format="%.8f")
    stats={"historical_fits":len(cases),"formal_cases":len(evidence),"snapshot_sha256":digest(args.snapshot),"selection_sha256":digest(args.run/"selection.json"),
           "registration_sha256":digest(args.reg),"station_month_sha256":digest(csv),"frozen_candidate_counts":chosen,
           "calibration_methods":dict(Counter(x[0]["calibration_method"] for x in cases.values())),"cases":evidence,"results":aggregate(table,evidence)}
    (args.output/"tail_paired.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("release","snapshot","run","data","reg","model-source","cfs","jma","taf","output"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())

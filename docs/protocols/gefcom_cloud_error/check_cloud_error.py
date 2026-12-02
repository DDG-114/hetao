"""Independently audit GEFCom signed cloud-error models on original masked rows."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from paired import CASES, EXTRA, ROW_KEYS, STAGES, digest, epochs, independent_taf, init_taf
from paired_audit import numeric_archive, replay_native

OUTPUT = {"canberra":"canberra_frozen_prediction", "direct":"cloud_direct_prediction",
          "cloud_balanced":"proxy_prediction", "signed_mixture":"point_prediction"}
LABELS = ("overforecast","ordinary","underforecast")
NAMES = ("frozen",*OUTPUT,"base_cfs")
PAIRS = (("frozen","canberra"),("direct","canberra"),("cloud_balanced","direct"),("signed_mixture","direct"))


def read(file):
    return json.loads(file.read_text())


def check_fits(run, baseline, cfg):
    frozen, prior = [read(p/"selection.json") for p in (run,baseline)]
    if len(prior)!=45 or set(frozen)!=set(prior):
        raise ValueError("Missing an original validation case")
    models = {}
    for key,value in frozen.items():
        path, old = run/key, baseline/key
        seal, predecessor = read(path), read(old)
        features = path.with_name("cloud_error_fit.json")
        saved = path.with_name("cloud_error_models.joblib")
        validation = path.with_name("validation_candidates.csv")
        if (digest(path)!=value or digest(old)!=prior[key] or digest(features)!=seal["cloud_error_fit_sha256"]
                or digest(validation)!=seal["validation_sha256"] or digest(saved)!=seal["models"][saved.name]
                or seal["inputs"]["cloud_error_paired_canberra_freeze"]!=prior[key]):
            raise ValueError("Chronological model or frozen selection was modified")
        summary = read(features)
        if (summary["latest_train_target_end_utc"]>predecessor["train_until_utc"]
            or summary["train_until_utc"]!=seal["train_until_utc"] or seal["train_until_utc"]!=predecessor["train_until_utc"]):
            raise ValueError("Training targets overlap original validation range")
        if tuple(summary["event_order"])!=LABELS or sum(summary["event_train_counts"])!=summary["daylight_train_rows"]:
            raise ValueError("The empirical class accounting does not exhaust training day")
        share, weight = [np.asarray(summary[k]) for k in ("regime_weight_share","regime_weight_applied")]
        active = share>=cfg["regime"]["minimum_train_weight_share"]
        expected = np.ones(8)
        expected[active] = np.clip(np.sqrt(np.median(share[active])/share[active]),*cfg["regime"]["balance_weight_clip"])
        if not np.allclose(weight,expected,rtol=0,atol=1e-12) or abs(share.sum()-1)>1e-12:
            raise ValueError("Training-only issued-weather regime limits changed")
        if pd.read_csv(validation).iloc[0].candidate!=seal["candidate"]:
            raise ValueError("Candidate differs from the originally frozen validation selection")
        old_file = old.with_name("taf_at_station.joblib")
        if digest(old_file)!=predecessor["models"][old_file.name]:
            raise ValueError("Matched Canberra learner differs from its original freeze")
        original = joblib.load(old_file)
        packed = joblib.load(saved)
        if packed["columns"]!=list(dict.fromkeys(original["columns"]+cfg["physical_inputs"])):
            raise ValueError("Feature registry differs from the matched control")
        variants=packed["models"]
        direct_settings=original["regressor"].get_params()
        if any(variants[n].get_params()!=direct_settings for n in ("direct","cloud_balanced")):
            raise ValueError("Matched direct learner settings changed")
        likelihood=variants["signed_mixture"]["likelihood"]
        if any(likelihood.get_params()[key]!=val for key,val in cfg["mixture"]["probability_model"].items()):
            raise ValueError("Mixture likelihood learner settings changed")
        if not all(np.array_equal(variants[n].feature_names_in_,summary["matched_feature_columns"]) for n in ("direct","cloud_balanced")) or not np.array_equal(likelihood.feature_names_in_,summary["matched_feature_columns"]):
            raise ValueError("The cloud mixture and direct heads do not use exactly matched forecast predictors")
        models[key]=(seal,summary)
    return models


def check_case(args):
    out,prior,seals,registration,case_cfg,archives,taf,stage,clock,task,product=args
    relative=Path(clock)/STAGES[stage]/f"gefcom_task_{task:02d}"/product
    current,old=out/relative,prior/relative
    source="test_predictions.csv.gz"
    a,b=(pd.read_csv(p/source,low_memory=False) for p in (old,current))
    for path,seal in ((current,seals[0]),(old,seals[1])):
        if read(path/"test.json")["selection_sha256"]!=seal:
            raise ValueError("Prediction refers to another validation seal")
    if any(not a[k].equals(b[k]) for k in set(a)-{"point_prediction","proxy_prediction","prediction"}) or not a.prediction.equals(b.canberra_frozen_prediction):
        raise ValueError("Original target, issue, weather, raw mask or paired baseline was altered")
    freeze,train=case_cfg
    yhat=sum(weight*b[OUTPUT[name]].to_numpy() for name,weight in freeze["weights"].items())
    if not np.allclose(yhat,b.prediction,rtol=0,atol=1.03e-8):
        raise ValueError("Frozen validation weights cannot reconstruct model prediction")
    issue,start,end=[epochs(b[k]) for k in ROW_KEYS[-3:]]
    timing=registration["clock"]
    latency=timing["TAF_sensitivity_minutes" if stage=="delay_sensitivity" else "TAF_primary_minutes"]
    taf_used=np.column_stack([*[epochs(b[k]) for k in EXTRA["taf"][:-1]],b.taf_original_source_row])
    if not np.array_equal(independent_taf(issue,start,end,latency,taf),taf_used):
        raise ValueError("Matched exact archive bulletin violates original timing")
    for key,extra in (("shortwave_current_cycle_utc",0),("shortwave_prior_cycle_utc",6),("interval_current_cycle_utc",0),
                      ("interval_prior_cycle_utc",6),("interval_centered_cycle_utc",0)):
        cycle=epochs(b[key])
        if ((cycle>=0)&(cycle+(timing["CFS_hours"]+extra)*3600>issue)).any():
            raise ValueError("Original CFS delivery buffer changed")
    weather_path=current/"cloud_error_probabilities.csv.gz"
    trace=pd.read_csv(weather_path)
    if not all(np.array_equal(x,y) for x,y in ((trace.zone,b.zone),(trace.step,b.step),(trace.issue_utc,issue),(trace.target_start_utc,start))):
        raise ValueError("Weather trace changed the original issue-target group")
    replay_native(b,trace,*archives,issue,start)
    radiation=trace[["band_window_transmission","point_transmission"]].astype(np.float32)
    rule=registration["regime"]
    consensus=radiation.mean(axis=1).to_numpy()
    state=np.searchsorted(rule["consensus_transmission_edges"],consensus,side="right")
    state[~np.isfinite(consensus)]=3
    active=((radiation.iloc[:,0]-radiation.iloc[:,1]).abs()>=rule["conflicting_models_absolute"]) | (trace[["band_window_transmission_revision","point_weather_revision"]].astype(np.float32).abs().max(axis=1)>=rule["recent_revision_absolute"])
    if not np.array_equal(state+active.to_numpy()*4,trace.cloud_error_regime):
        raise ValueError("As-issued weather strata do not reconstruct the registered mixture state")
    scale=np.clip(trace.point_clear.to_numpy(),registration["clear_scale_floor"],1.1)
    barrier=np.maximum(registration["minimum_tail_capacity_fraction"]/scale,registration["minimum_tail_clear_fraction"])
    is_day=trace.point_clear.ge(registration["daylight_threshold"]).to_numpy()
    if (not np.array_equal(is_day,trace.cloud_error_daylight)
            or not np.allclose(scale,trace.cloud_error_scale,rtol=0,atol=4e-8)
            or not np.allclose(barrier,trace.cloud_error_tail_barrier,rtol=0,atol=6e-8)):
        raise ValueError("Physical envelope and severe error barrier are inconsistent")
    p=trace[["cloud_error_prob_"+label for label in LABELS]].to_numpy()
    means=trace[["cloud_error_conditional_"+label for label in LABELS]].to_numpy()
    if not np.allclose(p.sum(axis=1),1,rtol=0,atol=1.6e-8) or not ((p>=0)&(p<=1)).all():
        raise ValueError("Mixture probabilities are not a distribution")
    if not ((means[:,0]<=-barrier+6e-8)&(np.abs(means[:,1])<=barrier+6e-8)&(means[:,2]>=barrier-6e-8)).all():
        raise ValueError("A cloud-error magnitude predicts a different sign class")
    expected=np.where(is_day,np.clip(b.operational_prediction+scale*(p*means).sum(axis=1),-.02,1.1),a.prediction)
    if not np.allclose(expected,b.point_prediction,rtol=0,atol=1.05e-7):
        raise ValueError("Signed mixture cannot reconstruct exact candidate from archived component probabilities and magnitudes")
    if any(not b[k][~is_day].equals(a.prediction[~is_day]) for k in [*OUTPUT.values(),"prediction"]):
        raise ValueError("The low production contexts did not preserve the exact Canberra forecast")
    valid=b.scored.to_numpy()&np.isfinite(b.observed)
    day=valid & is_day
    outcome=(b.observed.to_numpy()-b.operational_prediction.to_numpy())/scale
    actual=np.where(outcome<=-barrier,-1,np.where(outcome>=barrier,1,0))
    y=(actual[:,None] == np.asarray([-1,0,1]))
    probability={"predicted_class_sums":p[day].sum(axis=0).tolist(),"realized_class_count":y[day].sum(axis=0).tolist(),
                 "brier_3class_numerator":float(((p[day]-y[day])**2).sum()),
                 "train_climatology_brier_numerator":float(((np.asarray(train["historical_event_priors"])-y[day])**2).sum()),
                 "brier_sign_numerators":((p[day]-y[day])**2).sum(axis=0).tolist(),
                 "train_priors_sign_brier_numerators":((np.asarray(train["historical_event_priors"])-y[day])**2).sum(axis=0).tolist()}
    pred=b[["prediction",*OUTPUT.values(),"operational_prediction"]].to_numpy()
    squared=((pred-b.observed.to_numpy()[:,None])/b.capacity.to_numpy()[:,None])**2
    month=pd.to_datetime(start,unit="s",utc=True).tz_convert("Australia/Sydney" if clock=="local" else "UTC").strftime("%Y-%m")
    records=[]
    for scope,mask in (("official_all",valid),("daylight",day),("severe_overforecast",day & (actual==-1)),("severe_underforecast",day & (actual==1))):
        grouped = pd.DataFrame(squared[mask],columns=NAMES).assign(zone=b.zone[mask].to_numpy(),month=month[mask]).groupby(["zone","month"])
        grade=100*(1-np.sqrt(grouped.mean()))
        grade["points"]=grouped.size()
        if scope=="official_all" and abs(grade.frozen.groupby("zone").mean().mean()-read(current/"audit.json")["rmse_accuracy"])>1e-5:
            raise ValueError("Independent archived grade does not reproduce the official score audit")
        records.extend(grade.reset_index().assign(stage=stage,clock=clock,product=product,task=task,scope=scope).to_dict("records"))
    proof={"stage":stage,"clock":clock,"product":product,"task":task,"scored_points":int(valid.sum()),"daylight_scored":int(day.sum()),
           "new_prediction_sha256":digest(current/source),"old_prediction_sha256":digest(old/source),"probability_trace_sha256":digest(weather_path),
           "distribution_diagnostics":probability}
    return f"{stage}/{clock}/{product}/{task}",proof,records


def summarize(rows, cases):
    draws=(np.random.default_rng(114).integers(0,15,(10_000,5,1))+np.arange(3))%15
    draws=draws.reshape(10_000,15)
    products=[]
    for (stage,clock,product,scope),part in rows.groupby(["stage","clock","product","scope"],sort=False):
        by_month=part.groupby(["task","zone"])[list(NAMES)].mean().groupby("task").mean()
        paired={}
        for a,b in PAIRS:
            delta=by_month[a]-by_month[b]
            sample=delta.reindex(range(1,16)).to_numpy()[draws]
            sample=sample[np.isfinite(sample).any(axis=1)]
            interval=np.quantile(np.nanmean(sample,axis=1),[.025,.975]).tolist() if len(delta)>=6 else None
            paired[a+"_minus_"+b]={"delta_pp":float(delta.mean()),"month_wins":int(delta.gt(0).sum()),"95pct_contiguous_3month_block":interval}
        result={"stage":stage,"clock":clock,"product":product,"scope":scope,"score":by_month.mean().to_dict(),"pair":paired,
                "months":len(by_month),"observations":int(part.points.sum()),"months_at_95":int(by_month.frozen.ge(95).sum())}
        if scope=="daylight":
            matching=[v for v in cases.values() if (v["stage"],v["clock"],v["product"])==(stage,clock,product)]
            denom=sum(x["daylight_scored"] for x in matching)
            stats=[x["distribution_diagnostics"] for x in matching]
            mix, clim = (sum(row[key] for row in stats)/denom for key in ("brier_3class_numerator","train_climatology_brier_numerator"))
            result["probability"]={"mixture_brier":mix,"historical_climatology_brier":clim,"skill":1-mix/clim,
                                   "observed_class_fraction":(np.sum([x["realized_class_count"] for x in stats],axis=0)/denom).tolist(),
                                   "mean_probability":(np.sum([x["predicted_class_sums"] for x in stats],axis=0)/denom).tolist()}
        products.append(result)
    return products


def main(a):
    if (a.root/"run.exit").read_text().strip()!="0":
        raise ValueError("Cloud-error experiment must complete before independent audits")
    path=a.root/"run"
    reg=read(a.root/"registration.json")
    model=check_fits(path,a.prior,reg)
    inputs=next(iter(model.values()))[0]["inputs"]
    archives=(numeric_archive(a.cfs,inputs["flux_archive"]),numeric_archive(a.jma,inputs["four_cycles"]))
    taf=init_taf(a.taf)
    seals=tuple(digest(p/"selection.json") for p in (path,a.prior))
    all_work=[(path,a.prior,seals,reg,model[f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"],archives,taf,stage,clock,task,product)
              for stage in STAGES for clock,product in CASES for task in range(1,16)]
    cases,rows={},[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key,proof,results in pool.map(check_case,all_work):
            rows.extend(results)
            cases[key]=proof
            if len(cases)%15==0:
                print(key,len(cases),flush=True)
    a.out.mkdir(exist_ok=True,parents=True)
    data=pd.DataFrame(rows)
    csv=a.out/"cloud_error_station_months.csv"
    data.to_csv(csv,index=False,float_format="%.8f")
    parsed=summarize(data,cases)
    for r in parsed:
        if r["stage"]=="original_test" or r["scope"]!="official_all":
            continue
        release=read(a.root/(r["stage"]+".json"))
        frozen=next(x["average_rmse_accuracy"]["validation_frozen"] for x in release if (x["clock"],x["product"])==(r["clock"],r["product"]))
        if abs(r["score"]["frozen"]-frozen)>1e-6:
            raise ValueError("Original station/month grade differs from final delivered summary")
    choices={f"{clock}/{product}":dict(Counter(v[0]["candidate"] for key,v in model.items() if key.startswith(clock+"/") and f"/{product}/" in key)) for clock,product in CASES}
    summary={"selection_sha256":seals[0],"prior_sha256":seals[1],"registration_sha256":digest(a.root/"registration.json"),
             "fit_cases":len(model),"scoring_cases":len(cases),"station_month_sha256":digest(csv),"choices":choices,"scores":parsed,"cases":cases}
    (a.out/"cloud_error_paired.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","prior","cfs","jma","taf","out"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())

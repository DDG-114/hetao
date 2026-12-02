"""Independently replay both GEFCom extensions on exact original-score exports."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.data import sun_position

CASES = (("utc", "4h"), ("utc", "d1"), ("local", "d1"))
STAGES = {"original_test": "", "official_rolling": "official_rolling", "delay_sensitivity": "delay_sensitivity"}
LOCATIONS = {
    1: (-(35 + 16/60 + 30/3600), 149 + 6/60 + 49/3600),
    2: (-(35 + 23/60 + 32/3600), 149 + 4/60 + 1/3600),
    3: (-(35 + 32/60), 149 + 9/60),
}
LOOKUP_CLOCKS = ("issue_utc", "target_start_utc", "target_end_utc")
ROW_KEYS = ("zone", "step", "month", "capacity", "observed", "scored", *LOOKUP_CLOCKS)
INTERVAL = ("interval_current_cycle_utc", "interval_prior_cycle_utc", "interval_centered_cycle_utc", "interval_target_end_utc")
SHORTWAVE = ("shortwave_current_cycle_utc", "shortwave_prior_cycle_utc")
EXTRA = {"taf": ("taf_release_utc", "taf_issued_utc", "taf_start_utc", "taf_end_utc", "taf_original_source_row"),
         "atmosphere": ("atmosphere_current_cycle_utc", "atmosphere_prior_cycle_utc")}
EXPORT_MODELS = ("prediction","point_prediction","proxy_prediction","operational_prediction")
SCORES = ("new_frozen","new_matched","same_spec_control","prior_interval_frozen","base_cfs")
COMPARE = (("new_frozen","prior_interval_frozen"), ("new_matched","same_spec_control"),
           ("new_frozen","base_cfs"), ("same_spec_control","prior_interval_frozen"))
WINDOW = 21600


def digest(p):
    out = sha256()
    with p.open("rb") as f:
        while part := f.read(1 << 20):
            out.update(part)
    return out.hexdigest()


def get(p):
    return json.loads(p.read_text())


def epochs(s):
    ts = pd.to_datetime(s,utc=True,format="mixed")
    return np.where(ts.isna(),-1,ts.astype("int64")//10**9)


def init_taf(path):
    keep = ("release","issued","start","end","source_rows")
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in keep}


def independent_taf(issue, start, end, lag, archive):
    out=np.full((len(issue),5),-1,dtype=np.int64)
    versions=np.searchsorted(archive["release"],issue-lag*60,side="right")-1
    valid_from = archive["start"]
    valid_end = archive["end"]
    sequence = zip(issue,start,end,versions)
    for i,(now,a,b,v) in enumerate(sequence):
        # An eligible bulletin with future start does not yet supersede the earlier one.
        # A cancellation, void, expired or ambiguous latest issue prevents a fallback.
        while v >= 0 and valid_from[v] > a:
            v -= 1
        if v < 0 or valid_from[v] < 0 or valid_end[v] < b:
            continue
        row=np.asarray([arr[v] for arr in archive.values()],dtype=np.int64)
        if row[0] + lag*60 > now or row[1] + lag*60 > now or not row[2] <= a < b <= row[3]:
            raise ValueError("Independent TAF replay violated modeled latency or entire-hour validity")
        out[i]=row
    return out


def init_atmosphere(path):
    with np.load(path,allow_pickle=False) as f:
        cycles,weather,lat,lon,leads=f["cycle"],f["weather"],f["lat"],f["lon"],f["leads"]
    if len(cycles)!=3296 or not np.array_equal(leads,np.arange(6,91,6)):
        raise ValueError("Interesting but inconsistent CFS atmosphere timeline")
    by_zone={}
    for zone,(la,lo) in LOCATIONS.items():
        cells=np.argsort((lat-la)**2+((lon-lo)*np.cos(np.deg2rad(la)))**2,kind="stable")[:9]
        local=weather[:,:,cells,:]
        lw=np.isfinite(local[:,:,:,:2]).all(axis=(2,3))
        water=np.isfinite(local[:,:,:,2]).all(axis=2)
        by_zone[zone]=(lw,water)
    return cycles, by_zone


def independent_atmosphere(issue, start, site, hours, archive):
    schedule, zones=archive
    midpoint=start+1800
    seen=np.searchsorted(schedule,issue-hours*3600,side="right")-1
    block=midpoint//WINDOW*WINDOW
    answer=np.full(len(start),-1,dtype=np.int64)
    for zone,(lw,water) in zones.items():
        idx=np.flatnonzero(site==zone)
        for setback in range(15):
            remaining=idx[(answer[idx]<0)&(seen[idx]>=setback)]
            if not len(remaining):
                break
            index=seen[remaining]-setback
            seconds=schedule[index]
            lead=(block[remaining]-seconds)//WINDOW
            can=(lead>=1)&(lead<=14)
            ok=remaining[can]
            iv=index[can]
            k=lead[can]
            complete=lw[iv,k]&water[iv,k-1]&water[iv,k]
            answer[ok[complete]]=schedule[iv[complete]]
    if ((answer>=0)&(answer+hours*3600>issue)).any():
        raise ValueError("Native CFS source replay crossed publication delay")
    return answer


def fit_receipts(root, previous, channel, asset, manifest, proof, interval_proof):
    files = root/"run"
    before = previous/"run"
    signed=get(files/"selection.json")
    signed_before=get(before/"selection.json")
    if len(signed)!=45 or set(signed)!=set(signed_before):
        raise ValueError("The same 45 model combinations must be sealed on both sides")
    chosen = digest(files/"selection.json")
    frozen_before = digest(before/"selection.json")
    source_keys = {f"{channel}_data":digest(asset), f"{channel}_manifest":digest(manifest),
                   f"{channel}_native_checks":digest(proof), f"{channel}_registration":digest(root/"registration.md"),
                   "interval_clock_proof":digest(interval_proof)}
    report={}
    for key in signed:
        p=files/key
        q=before/key
        if signed[key]!=digest(p) or signed_before[key]!=digest(q):
            raise ValueError("Validation selections changed after freezing")
        new,old=get(p),get(q)
        if any(new["inputs"][k]!=v for k,v in source_keys.items()):
            raise ValueError("New archive, registration or proof doesn't match its validation signature")
        new_shared=set(new["inputs"])&set(old["inputs"])
        if any(new["inputs"][k]!=old["inputs"][k] for k in new_shared):
            raise ValueError("Shared frozen data inputs disagree")
        for cfg,folder in ((new,p.parent),(old,q.parent)):
            if cfg["validation_sha256"]!=digest(folder/"validation_candidates.csv"):
                raise ValueError("Validation score record changed")
            for file,value in cfg["models"].items():
                if digest(folder/file)!=value:
                    raise ValueError("Frozen model file changed")
        perf=f"comparable_without_{channel}.joblib"
        if new["models"][perf]!=old["models"]["interval_at_station.joblib"]:
            raise ValueError("Same feature interval model fit independently but output bytes differ")
        normal={k.replace(f"comparable_without_{channel}", "interval_at_station"):v for k,v in new["weights"].items()}
        upgraded_weight=new["weights"].get(f"{channel}_at_station",0.)
        report[key]={"same_control_hash":new["models"][perf],
                     "new_model_weight":upgraded_weight,"changed_selection":normal!=old["weights"],
                     "new_selection":new["weights"],"prior_selection":old["weights"],
                     "validation_cutoff":new["train_until_utc"]}
    return chosen, frozen_before, source_keys, report


def partition(root,clock,stage,task,product):
    return root/"run"/clock/STAGES[stage]/f"gefcom_task_{task:02d}"/product


def check_case(payload):
    root,prev,channel,archive,seal,before_seal,stage,clock,product,task = payload
    prior_stage = "official_rolling" if channel=="taf" and stage=="delay_sensitivity" else stage
    new=partition(root,clock,stage,task,product)
    previous=partition(prev,clock,prior_stage,task,product)
    old=pd.read_csv(previous/"test_predictions.csv.gz",usecols=[*ROW_KEYS,*EXPORT_MODELS,*INTERVAL,*SHORTWAVE])
    test=pd.read_csv(new/"test_predictions.csv.gz",usecols=[*ROW_KEYS,*EXPORT_MODELS,*INTERVAL,*SHORTWAVE,*EXTRA[channel]])
    assert all(test[k].equals(old[k]) for k in (*ROW_KEYS,*INTERVAL,*SHORTWAVE)), (new, "paired timestamps")
    assert np.array_equal(test.proxy_prediction,old.point_prediction), (new,"matched raw interval forecast")
    assert np.array_equal(test.operational_prediction,old.operational_prediction), (new,"underlying CFS incumbent")
    old_misc,new_misc=get(previous/"band_audit.json"),get(new/"band_audit.json")
    assert old_misc["cfs_baseline_sha256"] == new_misc["cfs_baseline_sha256"], (new,"CFS original test hash")
    selectors={"prior_interval_frozen":(previous,before_seal),"new_frozen":(new,seal)}
    for path,bound in selectors.values():
        if get(path/"test.json")["selection_sha256"]!=bound:
            raise ValueError(f"Forecast exports weren't tied to prior validation freeze: {path}")
    issue,start,end=[epochs(test[k]) for k in LOOKUP_CLOCKS]
    assert np.all(end==start+3600) and np.all(start>=issue)
    window=epochs(test.interval_target_end_utc)
    assert np.array_equal(window,((start+1800)//WINDOW+1)*WINDOW)
    observed=test.scored.to_numpy()&np.isfinite(test.observed)
    if (int(observed.sum())!=get(new/"audit.json")["observed_scoring_points"]
            or not test.loc[observed,"step"].le(4 if product=="4h" else 24).all()):
        raise ValueError(f"Official observation mask differs: {new}")
    lag=180 if stage=="delay_sensitivity" else 60
    hours=30 if stage=="delay_sensitivity" and channel=="atmosphere" else 12
    for field,extra in zip(INTERVAL[:3],(0,6,0)):
        stamps=epochs(test[field])
        if np.any((stamps>=0)&(stamps+(hours+extra)*3600>issue)):
            raise ValueError("Interval input issue-policy changed")
    if channel=="taf":
        live=np.column_stack([*[epochs(test[k]) for k in EXTRA[channel][:4]],test[EXTRA[channel][-1]]])
        expected=independent_taf(issue,start,end,lag,archive)
        assert np.array_equal(expected,live), (new,"original bulletin data/valid hours")
        seen=live[:,0]>=0
        coverage_actual = new_misc["taf_scored"]
    else:
        selected=independent_atmosphere(issue,start,test.zone.to_numpy(),hours,archive)
        prior=independent_atmosphere(issue-WINDOW,start,test.zone.to_numpy(),hours,archive)
        assert np.array_equal(selected,epochs(test[EXTRA[channel][0]])), (new,"CFS thermal current cycle")
        assert np.array_equal(prior,epochs(test[EXTRA[channel][1]])), (new,"CFS thermal older cycle")
        seen=selected>=0
        coverage_actual = new_misc["atmosphere_scored"]
        assert new_misc[EXTRA[channel][1]]==int((observed&(prior>=0)).sum())
    assert coverage_actual==int((seen&observed).sum()), new
    sun=np.full(len(test),-1.)
    first_utc=pd.to_datetime(start,unit="s",utc=True)
    for site,coords in LOCATIONS.items():
        on=test.zone.eq(site).to_numpy()
        sun[on]=sun_position(pd.DatetimeIndex(first_utc[on]),3600,*coords)[2]
    daylight=sun>0
    ranges={"official_all":observed,"daylight":observed&daylight,"daylight_extra_feature":observed&daylight&seen}
    y=test.observed.to_numpy()
    cap=test.capacity.to_numpy()
    predictions=[test.prediction,test.point_prediction,test.proxy_prediction,old.prediction,test.operational_prediction]
    errors=np.column_stack([((series.to_numpy()-y)/cap)**2 for series in predictions])
    assert np.isfinite(errors[observed]).all()
    calendar=first_utc.tz_convert("Australia/Sydney" if clock=="local" else "UTC").strftime("%Y-%m")
    scored = []
    for scope,keep in ranges.items():
        scores=pd.DataFrame(errors[keep],columns=SCORES)
        by=scores.assign(site=test.zone.to_numpy()[keep],month=calendar[keep]).groupby(["site","month"])
        seen_scores=100*(1-np.sqrt(by.mean()))
        seen_scores["points"]=by.size()
        scored.extend(seen_scores.reset_index().assign(scope=scope,task=task,clock=clock,product=product,stage=stage).to_dict("records"))
        if scope=="official_all":
            replay=seen_scores["new_frozen"].groupby("site").mean().mean()
            if abs(replay-get(new/"audit.json")["rmse_accuracy"])>1e-5:
                raise ValueError("Independent score changed")
    facts={"official_observed_points":int(observed.sum()),"all_prediction_rows":len(test),
           "scored_extra_eligible":int((observed&seen).sum()),
           "scored_daylight":int((observed&daylight).sum()),"scored_daylight_extra_eligible":int((observed&daylight&seen).sum()),
           "paired_original_control_export_sha256":digest(previous/"test_predictions.csv.gz"),
           "new_export_sha256":digest(new/"test_predictions.csv.gz"),
           "comparison_stage":prior_stage}
    return (f"{stage}/{clock}/{product}/{task}",facts),scored


def summarize(df):
    result=[]
    rng=np.random.default_rng(114)
    draws=(rng.integers(0,15,(10_000,5,1))+np.arange(3))%15
    draws=draws.reshape(10_000,15)
    for (stage,clock,product,scope),frame in df.groupby(["stage","clock","product","scope"],sort=False):
        monthly=frame.groupby(["task","site"])[list(SCORES)].mean().groupby("task").mean()
        row={"stage":stage,"clock":clock,"product":product,"scope":scope,
             "months_with_points":len(monthly),"station_months_with_points":len(frame),
             "scored_points":int(frame.points.sum()),"rmse_accuracy":{k:float(monthly[k].mean()) for k in SCORES},
             "months_new_frozen_at_95":int(monthly.new_frozen.ge(95).sum()),"paired":{}}
        for k,p in COMPARE:
            delta=monthly[k]-monthly[p]
            interval=None
            if len(delta)>=6:
                sampled=delta.reindex(range(1,16)).to_numpy()[draws]
                sampled=sampled[np.isfinite(sampled).any(axis=1)]
                interval=np.quantile(np.nanmean(sampled,axis=1),[.025,.975]).tolist()
            row["paired"][k+"_minus_"+p]={"delta_pp":float(delta.mean()),"months_improved":int(delta.gt(0).sum()),
                                          "95pct_3_consecutive_issue_month_block":interval}
        result.append(row)
    return result


def main(a):
    if (a.root/"run.exit").read_text().strip()!="0" or (a.previous/"run.exit").read_text().strip()!="0":
        raise ValueError("Both runs need successful terminal status")
    a.out.mkdir(parents=True,exist_ok=True)
    channel=a.channel
    data=init_taf(a.asset) if channel=="taf" else init_atmosphere(a.asset)
    seal,old_seal,sources,freezes=fit_receipts(a.root,a.previous,channel,a.asset,a.manifest,a.proof,a.interval_proof)
    jobs=[(a.root,a.previous,channel,data,seal,old_seal,stage,clock,product,task)
          for stage in STAGES for clock,product in CASES for task in range(1,16)]
    receipts={}
    records=[]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for (k,facts),scores in workers.map(check_case,jobs):
            receipts[k]=facts
            records.extend(scores)
            if len(receipts)%15==0:
                print(k,len(receipts),flush=True)
    table=pd.DataFrame.from_records(records)
    scores=summarize(table)
    for stage in ("official_rolling","delay_sensitivity"):
        base_report=get(a.root/(stage+".json"))
        for r in [s for s in scores if s["stage"]==stage and s["scope"]=="official_all"]:
            expected=next(s for s in base_report if (r["clock"],r["product"])==(s["clock"],s["product"]))
            if abs(expected["average_rmse_accuracy"]["validation_frozen"]-r["rmse_accuracy"]["new_frozen"])>1e-6:
                raise ValueError("Full paired offline RMSE does not match delivered reports")
    common = {"matched_control_model_bytes_exact":len(freezes),
              "paired_forecast_case_files_verified":len(receipts),"case_new_model_positive_weight":Counter(),
              "case_model_selection_changed":Counter()}
    for key,record in freezes.items():
        clock,product=key.split("/")[0],key.split("/")[2]
        label=f"{clock}/{product}"
        common["case_new_model_positive_weight"][label]+=record["new_model_weight"]>0
        common["case_model_selection_changed"][label]+=record["changed_selection"]
    csv=a.out/(channel+"_station_months.csv")
    table.to_csv(csv,index=False,float_format="%.8f")
    report={"channel":channel,"selection_sha256":seal,"prior_interval_selection_sha256":old_seal,"source_signatures":sources,
            "station_months_sha256":digest(csv),"summary":common,"freezes":freezes,"cases":receipts,"scores":scores}
    (a.out/(channel+"_paired.json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(common,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel",choices=("taf","atmosphere"),required=True)
    for key in ("root","previous","asset","manifest","proof","interval-proof","out"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())

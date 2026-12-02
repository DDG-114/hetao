"""Independently audit Canberra regional forecasts and their matched control."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from paired import CASES, EXTRA, LOCATIONS, ROW_KEYS, STAGES, digest, epochs, independent_taf, init_taf

KEYS = ["issue_utc", "target_start_utc", "step"]
OUTPUT = {"canberra":"canberra_frozen_prediction", "normalized_local":"regional_normalized_local_prediction",
          "shared_plus_local":"proxy_prediction", "ranked_shared_plus_local":"point_prediction"}
SCORES = ["regional_frozen", *OUTPUT, "base_cfs"]
COMPARE = [("regional_frozen","canberra"),("normalized_local","canberra"),("shared_plus_local","normalized_local"),
           ("ranked_shared_plus_local","shared_plus_local")]


def read(path):
    return json.loads(path.read_text())


def fit_replay(run, incumbent, spec):
    seal, original = (read(p/"selection.json") for p in (run,incumbent))
    if len(seal) != 45 or set(original) != set(seal):
        raise ValueError("Original validation freezes must all exist")
    receipts = {}
    for name, signed in seal.items():
        path, previous = run/name, incumbent/name
        cfg, old = read(path), read(previous)
        ranks = path.with_name("regional_rank_fit.json")
        validation = path.with_name("validation_candidates.csv")
        if (digest(path) != signed or digest(previous) != original[name] or digest(ranks) != cfg["regional_rank_sha256"]
                or digest(validation) != cfg["validation_sha256"] or cfg["inputs"]["regional_paired_canberra_freeze"] != original[name]):
            raise ValueError("Fit or selection differs from its original seal")
        expected_cutoff = old["train_until_utc"]
        rank_info = read(ranks)
        if (cfg["train_until_utc"] != expected_cutoff or rank_info["original_cutoff_utc"] != expected_cutoff
                or rank_info["latest_weather_target_end_utc"] > expected_cutoff):
            raise ValueError("Weather calibration or meter target crossed original validation cutoff")
        if set(rank_info["rank"]) != set(spec["rank"]["columns"]):
            raise ValueError("Dynamically ranked feature registry changed")
        for key, fitted in rank_info["rank"].items():
            if sum(box["n"] for box in fitted["bins"].values()) != fitted["n"]:
                raise ValueError("Rank features are not partitioned into disjoint solar-elevation bins")
            for sample, quantiles in [(fitted["n"],fitted["all"])]+[(x["n"],x["quantiles"]) for x in fitted["bins"].values()]:
                if sample >= spec["rank"]["minimum_groups"] and (len(quantiles)!=len(spec["rank"]["probabilities"]) or (np.diff(quantiles)<0).any()):
                    raise ValueError("Invalid calibrated weather quantile knots")
        model_file = previous.with_name("taf_at_station.joblib")
        if digest(model_file) != old["models"][model_file.name]:
            raise ValueError("Original predictor bytes changed")
        fixed = joblib.load(model_file)
        for model_name in OUTPUT:
            if model_name == "canberra":
                continue
            model_file = path.with_name(model_name+".joblib")
            if digest(model_file) != cfg["models"][model_file.name]:
                raise ValueError("Regional model was changed after validation")
            model = joblib.load(model_file)
            if model["columns"] != fixed["columns"]:
                raise ValueError("Matched local feature list changed")
            if model_name == "normalized_local":
                learners = [model["regressor"]]
            else:
                if set(model["deviations"]) != set(LOCATIONS) or model["shared_groups"] != rank_info["shared_daylight_training_groups"]:
                    raise ValueError("A regional type does not contain all three registered historical station corrections")
                learners = [model["common"],*model["deviations"].values()]
            if any(x.get_params()!=fixed["regressor"].get_params() for x in learners):
                raise ValueError("Matched learner hyperparameters changed")
        table = pd.read_csv(validation)
        if table.iloc[0].candidate != cfg["candidate"] or not table.margin.is_monotonic_decreasing:
            raise ValueError("Held-out selection no longer follows original validation ordering")
        receipts[name]=cfg
    return receipts


def numeric_archive(path, expected_hash):
    if digest(path) != expected_hash:
        raise ValueError("Regional trial uses weather bytes different from the original parent archive")
    with np.load(path, allow_pickle=False) as archive:
        data = {key:archive[key] for key in ("cycle","lat","lon","weather","leads")}
        if "available" in archive.files:
            data["available"] = archive["available"]
    data["grid"] = {}
    for zone, (lat,lon) in LOCATIONS.items():
        dist = (data["lat"]-lat)**2 + ((data["lon"]-lon)*np.cos(np.deg2rad(lat)))**2
        idx = np.argsort(dist,kind="stable")[:4]
        weights = 1./np.maximum(dist[idx],1e-10)
        data["grid"][zone] = (idx,weights/weights.sum())
    return data


def checked_lookup(x, valid_clock):
    key = np.searchsorted(x,valid_clock)
    if (key>=len(x)).any() or not np.array_equal(x[key],valid_clock):
        raise ValueError("Choice uses a timestamp absent in the native forecast archive")
    return key


def replay_native(frame, weather, cfs, jma, issue, start):
    midpoint = start+1800
    ending = (midpoint//21600+1)*21600
    if not np.array_equal(ending,epochs(frame.interval_target_end_utc)):
        raise ValueError("As-issued CFS flux represents a different native current interval")
    cfs_stamp = epochs(frame.interval_current_cycle_utc)
    jma_stamp = epochs(frame.point_cycle_utc)
    jma_ready = epochs(frame.point_received_utc)
    results = {"band_window_transmission":np.full(len(frame),np.nan), "point_transmission":np.full(len(frame),np.nan)}
    for zone in LOCATIONS:
        site = frame.zone.to_numpy()==zone
        available = site & (cfs_stamp>=0)
        rid = checked_lookup(cfs["cycle"],cfs_stamp[available])
        native_idx = checked_lookup(cfs["leads"],(ending[available]-cfs_stamp[available])//3600)
        grid, weights = cfs["grid"][zone]
        value = cfs["weather"][rid[:,None],native_idx[:,None],grid]
        clear = value[...,1]
        cf = np.where(clear>30,value[...,0]/np.maximum(clear,30.),np.nan).clip(0,1.25)
        results["band_window_transmission"][available] = cf@weights
        available = site & (jma_stamp>=0)
        rid = checked_lookup(jma["cycle"],jma_stamp[available])
        initial = jma["leads"][0]
        boundary = ((midpoint[available]-jma_stamp[available])/3600.-initial)/6.
        low, high = np.floor(boundary).astype(int), np.ceil(boundary).astype(int)
        arrival = np.maximum(jma["available"][rid,low],jma["available"][rid,high])
        if not np.array_equal(arrival,jma_ready[available]) or (jma_stamp[available]+21600>issue[available]).any():
            raise ValueError("Original JMA data arrival does not certify both forecast interpolation endpoints")
        weights_between = (boundary-low).astype(np.float32)[:,None,None]
        grid, weights = jma["grid"][zone]
        old = jma["weather"][rid[:,None],low[:,None],grid]
        new = jma["weather"][rid[:,None],high[:,None],grid]
        state = (1.-weights_between)*old+weights_between*new
        l,m,h = np.moveaxis(np.clip(state[...,4:7]/100.,0,1),-1,0)
        opaque = 1-(1-.92*l)*(1-.68*m)*(1-.37*h)
        results["point_transmission"][available] = (1-.82*opaque**1.45)@weights
    for k,value in results.items():
        if not np.allclose(value,weather[k],equal_nan=True,rtol=0,atol=1.2e-7):
            raise ValueError(f"Independently decoded forecast values differ in common regional context: {k}")


def check_case(item):
    root, prior, seals, spec, by_taf, native_archives, cfg, stage, clock, task, product = item
    key = Path(clock)/STAGES[stage]/f"gefcom_task_{task:02d}"/product
    newer, old = root/key, prior/key
    name = "test_predictions.csv.gz"
    a = pd.read_csv(old/name, low_memory=False)
    b = pd.read_csv(newer/name, low_memory=False)
    compare = set(a)-{"point_prediction","proxy_prediction","prediction"}
    if not all(a[k].equals(b[k]) for k in compare) or not a.prediction.equals(b.canberra_frozen_prediction):
        raise ValueError(f"Original pointwise scoring data, common weather clocks or matched Canberra prediction changed: {key}")
    for folder, seal in ((newer,seals[0]),(old,seals[1])):
        if read(folder/"test.json")["selection_sha256"] != seal:
            raise ValueError("Held-out forecasts differ from their original validation freezes")
    timing = spec["clock_policy"]
    lag = timing["delayed_taf_minutes" if stage == "delay_sensitivity" else "main_taf_minutes"]
    issue, start, end = [epochs(b[k]) for k in ROW_KEYS[-3:]]
    forecast_offsets = np.column_stack([*[epochs(b[k]) for k in EXTRA["taf"][:-1]], b[EXTRA["taf"][-1]]])
    if not np.array_equal(independent_taf(issue,start,end,lag,by_taf),forecast_offsets):
        raise ValueError("Original Canberra operational bulletin does not reconstruct the exported valid-time weather")
    for k, extra in (("shortwave_current_cycle_utc",0),("shortwave_prior_cycle_utc",6),
                     ("interval_current_cycle_utc",0),("interval_prior_cycle_utc",6),("interval_centered_cycle_utc",0)):
        cycle = epochs(b[k])
        if ((cycle>=0) & (cycle+(timing["cfs_receipt_hours"]+extra)*3600>issue)).any():
            raise ValueError(f"Original flux issue missed its registered conservative publication clock: {k}")
    for file_key in ("point_received_utc","point_old_received_utc","six_file_utc","six_prior_file_utc"):
        if (epochs(b[file_key])>issue).any():
            raise ValueError(f"Japanese source publication exceeds issue: {file_key}")
    predicted = sum(w*b[OUTPUT[k]].to_numpy() for k,w in cfg["weights"].items())
    if not np.allclose(predicted,b.prediction,rtol=0,atol=1.01e-8):
        raise ValueError("Regional forecast does not implement fixed weights")
    context_file = newer/"regional_weather_inputs.csv.gz"
    weather = pd.read_csv(context_file)
    if not (np.array_equal(weather.zone,b.zone) and np.array_equal(weather.step,b.step)
            and np.array_equal(weather.issue_utc,issue) and np.array_equal(weather.target_start_utc,start)):
        raise ValueError("Auxiliary forecast climate inputs changed issue/target keys")
    replay_native(b,weather,*native_archives,issue,start)
    weather_group = weather.groupby(KEYS,sort=False)
    counts = weather_group.zone.nunique()
    if not counts.eq(3).all() or len(weather) != 3*len(counts):
        raise ValueError("Regional snapshot depends on completeness of observed station power")
    f = weather_group[["band_window_transmission","point_transmission"]].transform("mean")
    for var in f:
        if not np.allclose(f[var],weather["regional_"+var+"_mean"],equal_nan=True,rtol=0,atol=1.2e-7):
            raise ValueError("Three-site regional input does not equal aggregation of independently available station forecasts")
    if not np.allclose(f.iloc[:,0]-f.iloc[:,1],weather.regional_model_disagreement,equal_nan=True,rtol=0,atol=2.4e-7):
        raise ValueError("Regional disagreement does not match the CFS and JMA station inputs")
    day = weather.point_clear.to_numpy() >= spec["scale"]["min_daylight_clear"]
    if any(not a.prediction[~day].equals(b[col][~day]) for col in (*OUTPUT.values(),"prediction")):
        raise ValueError("A regional correction changed an unlit baseline forecast")
    valid = b.scored & np.isfinite(b.observed)
    forecasts = b[["prediction",*OUTPUT.values(),"operational_prediction"]].to_numpy()
    sq = ((forecasts-b.observed.to_numpy()[:,None])/b.capacity.to_numpy()[:,None])**2
    months = pd.to_datetime(start,unit="s",utc=True).tz_convert("Australia/Sydney" if clock=="local" else "UTC").strftime("%Y-%m")
    records = []
    for scope, use in (("official_all",valid),("registered_daylight",valid & day)):
        group = pd.DataFrame(sq[use],columns=SCORES).assign(zone=b.zone[use].to_numpy(),month=months[use]).groupby(["zone","month"])
        grade = 100*(1-np.sqrt(group.mean()))
        grade["points"] = group.size()
        if scope=="official_all" and abs(grade.regional_frozen.groupby("zone").mean().mean()-read(newer/"audit.json")["rmse_accuracy"])>1e-5:
            raise ValueError("Independently calculated official score differs")
        records.extend(grade.reset_index().assign(stage=stage,clock=clock,task=task,product=product,scope=scope).to_dict("records"))
    proof = {"regional_prediction_sha256":digest(newer/name), "matched_canberra_prediction_sha256":digest(old/name),
             "weather_context_sha256":digest(context_file), "registered_context_groups":len(counts), "observed_scored":int(valid.sum()),
             "daylight_scored":int((valid & day).sum()),"matched_original_taf_rows":int((valid & (forecast_offsets[:,-1]>=0)).sum()),
             "changed_forecasts":int((valid & (b.prediction!=a.prediction)).sum())}
    return f"{stage}/{clock}/{product}/{task}", proof, records


def aggregate(data):
    draws = (np.random.default_rng(114).integers(0,15,(10_000,5,1))+np.arange(3))%15
    draws = draws.reshape(10_000,15)
    result = []
    for (stage,clock,product,scope), subset in data.groupby(["stage","clock","product","scope"],sort=False):
        table = subset.groupby(["task","zone"])[SCORES].mean().groupby("task").mean()
        if len(table)!=15:
            raise ValueError("Expected every month in the fixed score and daylight cohorts")
        pairs = {}
        for lhs,rhs in COMPARE:
            delta = (table[lhs]-table[rhs]).sort_index().to_numpy()
            pairs[lhs+"_minus_"+rhs] = {"delta_pp":float(delta.mean()),"month_wins":int((delta>0).sum()),
                                       "95pct_contiguous_3month_block":np.quantile(delta[draws].mean(axis=1),[.025,.975]).tolist()}
        result.append({"stage":stage,"clock":clock,"product":product,"scope":scope,"months":len(table),"scored_points":int(subset.points.sum()),
                       "months_at_95":int(table.regional_frozen.ge(95).sum()),"score":table.mean().to_dict(),"pair":pairs})
    return result


def main(args):
    if (args.root/"run.exit").read_text().strip()!="0":
        raise ValueError("Requires completed forecasting job")
    root = args.root/"run"
    cfg = read(args.root/"registration.json")
    seal = tuple(digest(path/"selection.json") for path in (root,args.prior))
    fits = fit_replay(root,args.prior,cfg)
    native = init_taf(args.taf)
    signed = next(iter(fits.values()))["inputs"]
    archives = (numeric_archive(args.cfs,signed["flux_archive"]), numeric_archive(args.jma,signed["four_cycles"]))
    jobs = [(root,args.prior,seal,cfg,native,archives,fits[f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"],stage,clock,task,product)
            for stage in STAGES for clock,product in CASES for task in range(1,16)]
    proofs, records = {}, []
    with ThreadPoolExecutor(max_workers=6) as threads:
        for key, evidence, rows in threads.map(check_case,jobs):
            proofs[key]=evidence
            records.extend(rows)
            if len(proofs)%15==0:
                print(key,len(proofs),flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(records)
    csv = args.out/"regional_station_months.csv"
    table.to_csv(csv,index=False,float_format="%.8f")
    results = aggregate(table)
    for x in results:
        if x["stage"]=="original_test" or x["scope"]!="official_all":
            continue
        expected = read(args.root/(x["stage"]+".json"))
        score = next(y["average_rmse_accuracy"]["validation_frozen"] for y in expected if (y["clock"],y["product"])==(x["clock"],x["product"]))
        if abs(score-x["score"]["regional_frozen"])>1e-6:
            raise ValueError("Final published score does not match independent rows")
    choices={f"{clock}/{product}":dict(Counter(v["candidate"] for k,v in fits.items() if k.startswith(clock+"/") and f"/{product}/" in k))
             for clock,product in CASES}
    report={"registration_sha256":digest(args.root/"registration.json"),"regional_selection_sha256":seal[0],"canberra_selection_sha256":seal[1],
            "validated_fits":len(fits),"validated_cases":len(proofs),"frozen_choices":choices,"signed_station_month_csv":digest(csv),"cases":proofs,"scores":results}
    (args.out/"regional_paired.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","prior","taf","cfs","jma","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    main(parser.parse_args())

"""Bound discrete choice among signed, scored GEFCom forecasts using test truth only."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import json

import numpy as np
import pandas as pd

STANDARD = (
    "panel/official_rolling",
    "jma/official_rolling",
    "satellite/official_rolling",
    "radar_area/official_rolling",
    "radar/official_rolling",
    "sequence/official_rolling",
)
KEYS = ("issue_utc", "target_start_utc", "target_end_utc", "zone", "step")
COLS = (*KEYS, "observed", "prediction", "scored", "capacity")
EXTRA = ("proxy_prediction", "point_prediction", "point_cfs_prediction")
HORIZONS = (("utc","4h"),("utc","d1"),("local","d1"))
CUTOFF = 95


def loaded(path, horizon, manifest, root, signatures):
    name = str(path.relative_to(root))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest[name]:
        raise ValueError(f"Hash mismatch for {path}")
    signatures[name] = digest
    audit_file = path.with_name("audit.json")
    audit_name = str(audit_file.relative_to(root))
    if hashlib.sha256(audit_file.read_bytes()).hexdigest() != manifest[audit_name]:
        raise ValueError(f"Audit hash mismatch for {path}")
    audit = json.loads(audit_file.read_text())
    if not audit["raw_truth_verified"] or not audit["availability_verified_under_configured_lags"]:
        raise ValueError(f"Incomplete upstream audit for {path}")
    df = pd.read_csv(path,usecols=lambda k: k in (*COLS,*EXTRA))
    for name in KEYS[:3]:
        df[name] = pd.to_datetime(df[name], utc=True, format="mixed")
    active = df.step.eq(4) if horizon == "4h" else df.step.between(1,24)
    if not active.equals(df.scored) or not df.capacity.eq(1).all():
        raise ValueError(f"Forecast mask or capacity changed in {path}")
    df = df.loc[active].set_index(list(KEYS)).sort_index()
    qualified = df.observed.notna()
    if df.index.has_duplicates or int(qualified.sum()) != audit["observed_scoring_points"]:
        raise ValueError(f"Forecast alignment problem in {path}")
    if not np.isfinite(df[["prediction",*filter(lambda k: k in df, EXTRA)]].loc[qualified].to_numpy()).all():
        raise ValueError(f"Missing quoted predictions in {path}")
    return df


def make_tasks(evidence, clock, horizon, manifest, root, hashes, with_ir4):
    main = f"cfs_shortwave/{clock}/official_rolling"
    branch = [main, f"cfs_shortwave/{clock}/delay_sensitivity", f"station_position/{clock}/official_rolling",
              f"operational/{clock}/official_rolling"]
    if with_ir4:
        branch += [f"mtsat_ir4/{clock}/official_rolling", f"mtsat_ir4/{clock}/delay_sensitivity"]
    if clock == "local":
        branch += ["civil/official_rolling","civil_weather/official_rolling"]
    else:
        branch += STANDARD
        if horizon == "d1":
            branch += ["station_clock/previous/official_rolling","station_clock/midnight/official_rolling"]
    rows, excluded = [], {}
    for task in range(1,16):
        anchor = None
        bank = {}
        prefix = f"gefcom_task_{task:02d}/{horizon}/test_predictions.csv.gz"
        for parent in branch:
            path = evidence/parent/prefix
            df = loaded(path,horizon,manifest,root,hashes)
            if anchor is None:
                anchor = df
            if not df.index.equals(anchor.index):
                excluded.setdefault(parent, []).append(task)
                continue
            if not np.array_equal(df.observed.to_numpy(),anchor.observed.to_numpy(),equal_nan=True):
                raise ValueError(f"Different observed quantities in signed archive {path}")
            name = parent.replace("/official_rolling","").replace("cfs_shortwave/"+clock,"CFSv2")
            bank[name] = df.prediction
            for col in EXTRA:
                if parent.startswith(("cfs_shortwave","station_position")) and col in df:
                    bank[name+"/"+col.removesuffix("_prediction")] = df[col]
        valid = anchor.observed.notna()
        table = pd.DataFrame(bank).loc[valid]
        calendar = pd.DatetimeIndex(table.index.get_level_values("target_start_utc"))
        calendar = calendar.tz_convert("Australia/Sydney") if clock == "local" else calendar
        zones = table.index.get_level_values("zone")
        rows.append((task, calendar, zones, table, anchor.observed.loc[valid]))
    intersection = sorted(set.intersection(*(set(x[3]) for x in rows)))
    return [(i,dates,zones,pred[intersection],actual) for i,dates,zones,pred,actual in rows],excluded


def unique_streams(tasks, names):
    already, aliases, distinct = {}, {}, []
    for name in names:
        h = hashlib.sha256()
        for _, _, _, table, _ in tasks:
            h.update(table[name].to_numpy(dtype="<f8").tobytes())
        value = h.hexdigest()
        if value in already:
            aliases[name] = already[value]
        else:
            already[value] = name
            distinct.append(name)
    return distinct, aliases


def min_pool(errors, keys):
    summed = errors.groupby(keys,sort=False).sum()
    index = summed.idxmin(axis=1)
    assignment = index.reindex(keys).to_numpy()
    reason = dict(index.value_counts())
    picked = errors.to_numpy()[np.arange(len(errors)),errors.columns.get_indexer(assignment)]
    return picked,reason


def evaluate(tasks, allowed, anchor="CFSv2"):
    records, picked = [], {}
    for i,dates,zones,forecasts,actual in tasks:
        prediction = forecasts[allowed]
        truth = actual.to_numpy()
        errors = prediction.sub(actual,axis=0).pow(2).reset_index(drop=True)
        day, day_inverse = np.unique(dates.date, return_inverse=True)
        hour, hour_inverse = np.unique(dates.asi8, return_inverse=True)
        station_day = pd.factorize(pd.MultiIndex.from_arrays([zones,day_inverse]))[0]
        station_month = pd.factorize(pd.MultiIndex.from_arrays([zones,dates.strftime("%Y-%m")]))[0]
        if len(np.unique(station_month)) != 3:
            raise ValueError("Month coverage differs from official three-station single-month score")
        choices = {}
        for name, keys in (("month_shared", np.zeros(len(errors),dtype=int)), ("day_shared",day_inverse),
                           ("day_per_station",station_day), ("hour_shared",hour_inverse)):
            values, reason = min_pool(errors,keys)
            choices[name] = values
            counts = picked.setdefault(name,{})
            for key, count in reason.items():
                counts[key] = counts.get(key,0)+int(count)
        low, high = prediction.min(axis=1).to_numpy(), prediction.max(axis=1).to_numpy()
        discrete = errors.min(axis=1).to_numpy()
        pool = {"causal_frozen": errors[anchor].to_numpy(), **choices,
                "hour_per_station": discrete, "convex_range_hour_per_station": (np.clip(truth,low,high)-truth)**2}
        raw = dict(task=i, target_month=dates.strftime("%Y-%m")[0], scored_points=len(errors), civil_days=len(day),
                   target_hours=len(hour), improves_points=int((discrete < errors[anchor]).sum()),
                   power_within_candidate_range_points=int(((low<=truth)&(truth<=high)).sum()))
        for name,values in pool.items():
            scores=100*(1-np.sqrt(np.bincount(station_month,weights=values) / np.bincount(station_month)))
            raw[name]=float(scores.mean())
            raw[name+"_stations_at_95"]=int((scores >= CUTOFF).sum())
        records.append(raw)
    by_month = pd.DataFrame(records)
    return by_month, picked


def main(args):
    root = args.root
    evidence = root/"evidence"
    manifest_path = root/"证据文件.sha256"
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = dict(line.strip("\n").split("  ",1)[::-1] for line in manifest_path.read_text().splitlines())
    args.output.mkdir(parents=True,exist_ok=True)
    report, hashes, all_rows = [], {}, []
    for clock,horizon in HORIZONS:
        rows, excluded = make_tasks(evidence,clock,horizon,manifest,root,hashes,args.include_mtsat_ir4)
        for pool in ("release","release_and_matched_arms"):
            models = [x for x in rows[0][3] if pool != "release" or x.split("/")[-1] not in {"proxy","point","point_cfs"}]
            count = len(models)
            models, aliases = unique_streams(rows,models)
            scores, picked = evaluate(rows,models)
            labels = ("causal_frozen","month_shared","day_shared","day_per_station","hour_shared","hour_per_station","convex_range_hour_per_station")
            metrics = {k:dict(accuracy=float(scores[k].mean()), months_at_95=int(scores[k].ge(95).sum()),
                              station_months_at_95=int(scores[k+"_stations_at_95"].sum())) for k in labels}
            report.append(dict(clock=clock,horizon=horizon,pool=pool,candidates=models,candidate_streams_before_deduplication=count,
                               exact_prediction_duplicates=aliases,invalid_issue_alignment=excluded,months=len(scores),
                               points=int(scores.scored_points.sum()),civil_days=int(scores.civil_days.sum()),
                               target_hours=int(scores.target_hours.sum()),metrics=metrics,choice_counts=picked))
            scores.insert(0,"candidate_pool",pool)
            scores.insert(0,"horizon",horizon)
            scores.insert(0,"clock",clock)
            all_rows.append(scores)
    pd.concat(all_rows,ignore_index=True).to_csv(args.output/"GEFCom事后选择空间.csv",index=False,float_format="%.7f")
    result = dict(test_truth_used_for_oracle_choices_and_scores=True,
                  normalised_capacity=1, include_mtsat_ir4=args.include_mtsat_ir4, signed_manifest_sha256=digest,
                  source_path_sha256=hashes, report=report)
    (args.output/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    for x in report:
        print(x["clock"],x["horizon"],x["pool"],len(x["candidates"]),x["points"],x["civil_days"],"excluding",x["invalid_issue_alignment"])
        print({k:(round(v["accuracy"],5),v["months_at_95"],v["station_months_at_95"]) for k,v in x["metrics"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--include-mtsat-ir4", action="store_true")
    main(p.parse_args())

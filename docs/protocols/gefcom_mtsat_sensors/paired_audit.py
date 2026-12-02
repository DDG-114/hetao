"""Independently replay source scans, frozen rank fitting, and paired GEFCom outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from open_solar.data import sun_position
from paired import CASES, EXTRA, LOCATIONS, ROW_KEYS, STAGES, digest, epochs, independent_taf, init_taf

MODELS = ("satellite_frozen", "prior_canberra", "pooled", "sensor_specific", "base_cfs")
DELTAS = (("satellite_frozen", "prior_canberra"), ("sensor_specific", "pooled"), ("pooled", "prior_canberra"))
BANDS = ("ir4", "vis")
CANDIDATE_COLUMNS = {"prior_canberra": "canberra_frozen_prediction", "satellite_pooled": "proxy_prediction",
                     "satellite_sensor": "point_prediction"}


def read(path):
    return json.loads(path.read_text())


def archive_input(path, name, frozen_inputs, registration, reference):
    key = "sensor_ir4" if name == "ir4" else "sensor_visible"
    manifest = path.parent / "source.json"
    proof = read(manifest)
    if digest(path) != frozen_inputs[key + "_archive"] or digest(manifest) != frozen_inputs[key + "_manifest"]:
        raise ValueError("Source imagery or receipt differs from the frozen clock")
    with np.load(path, allow_pickle=False) as f:
        grid, source_clock, length = f["image"], f["scan"], f["lengths"]
        lat, lon = f["lat"], f["lon"]
        usable = np.flatnonzero((length > 0) & (grid.min(axis=(1, 2)) < 255))
        if not np.array_equal(source_clock, reference["scan"]) or str(f["band"]).lower() != name:
            raise ValueError("Source scenes diverge from their fixed IR1 clock")
        clock = source_clock[usable]
        source_labels = label(clock, registration)
        if not (np.diff(clock) > 0).all() or len(usable) != proof["matching_scans"]:
            raise ValueError("Unexpected source coverage or duplicate scans")
        sun = sun_position(pd.to_datetime(clock, unit="s", utc=True), 0, -35.39, 149.10)[2]
        groups = np.searchsorted(registration["scene_sun_sine_bin_edges"], sun, side="right")
        by_zone = {}
        for zone, (la, lo) in LOCATIONS.items():
            row, col = np.abs(lat-la).argmin(), np.abs(lon-lo).argmin()
            values = grid[usable, row, col].astype(float)
            values[values == 255] = np.nan
            if name == "vis":
                by_zone[zone] = {"visible_brightness": values / 254.}
            else:
                ir1 = reference["station_smoothed"][zone][usable].astype(float)
                ir1[ir1 == 255] = np.nan
                ir1 = 300. - ir1 * 100. / 254.
                ir4 = 300. - values * 100. / 254.
                by_zone[zone] = {"ir1_kelvin": ir1, "ir4_kelvin": ir4, "ir4_minus_ir1_kelvin": ir4-ir1}
    return clock, source_labels, groups, by_zone


def replay_ir1_at_stations(path, motion_path, expected_motion_sha):
    if digest(motion_path) != expected_motion_sha:
        raise ValueError("IR1 motion crop differs from the frozen archive")
    with np.load(path, allow_pickle=False) as f:
        raw_scene = {key: f[key] for key in ("scan", "image", "lat", "lon")}
    with np.load(motion_path, allow_pickle=False) as f:
        if str(f["source_sha256"]) != digest(path) or not np.array_equal(f["scan"], raw_scene["scan"]):
            raise ValueError("Signed motion archive disagrees with its original IR1 scene source")
        motion_crop = f["raw"]
    original = raw_scene.pop("image")
    camera = {}
    for zone, (la, lo) in LOCATIONS.items():
        y, x = np.abs(raw_scene["lat"]-la).argmin(), np.abs(raw_scene["lon"]-lo).argmin()
        # The .9-pixel filter truncates at 4 sigma, so a radius of 5 encloses all weights.
        native = original[:, y-5:y+6, x-5:x+6]
        valid = native != 255
        values = gaussian_filter(np.where(valid, native, 0).astype(np.float32), (0, .9, .9))[:,5,5]
        weights = gaussian_filter(valid.astype(np.float32), (0, .9, .9))[:,5,5]
        color = np.divide(values, weights, out=np.full_like(values, np.nan), where=weights>.12)
        encoded = np.where(np.isfinite(color), np.rint(np.clip(color,0,254)), 255).astype(np.uint8)
        if not np.array_equal(encoded, motion_crop[:,y,x]):
            raise ValueError(f"Original IR1 display samples cannot reproduce causal regional smoothing at station {zone}")
        camera[zone] = encoded
    raw_scene["station_smoothed"] = camera
    return raw_scene


def label(clock, registration):
    source = np.where(clock >= 0, 2, -1)
    for begin, end in registration["sensor_intervals_utc"]:
        a, b = pd.Timestamp(begin).timestamp(), pd.Timestamp(end).timestamp()
        source[(clock >= a) & (clock < b)] = 1
    return source


def ranks_before(archives, cut, registration):
    pad = registration["lag"]["conservative_scan_completion_minutes"]
    lag = registration["lag"]["main_minutes_after_completion"]
    n_bins = len(registration["scene_sun_sine_bin_edges"]) + 1
    quantiles = registration["rank_quantiles"]
    minimum = registration["minimum_unique_scenes_per_bin"]
    calculated = {}
    for clocks, labels, bins, by_zone in archives.values():
        timely = clocks <= cut - (pad+lag)*60
        for zone, fields in by_zone.items():
            out = calculated.setdefault(str(zone), {})
            for field, values in fields.items():
                valid = timely & np.isfinite(values)
                def stats(mask):
                    sample = values[mask]
                    return {"n": len(sample), "knots": np.quantile(sample, quantiles).tolist() if len(sample) >= minimum else []}
                out[field] = {"pooled_all": stats(valid), "latest_nominal_scene": int(max(clocks[valid], default=-1)), "bins": {}}
                for b in range(n_bins):
                    eligible = valid & (bins == b)
                    out[field]["bins"][str(b)] = {"pooled": stats(eligible), "1": stats(eligible & (labels == 1)),
                                                    "2": stats(eligible & (labels == 2))}
    return calculated


def compare_rank_curves(left, right, trail=()):
    if set(left) != set(right):
        raise ValueError("Available station calibration or feature bins changed")
    for key in left:
        if isinstance(left[key], dict):
            compare_rank_curves(left[key], right[key], (*trail, key))
        elif isinstance(left[key], list):
            if len(left[key]) != len(right[key]) or not np.allclose(left[key], right[key], atol=2e-11, rtol=0):
                raise ValueError(f"Frozen rank curve disagrees at {(*trail, key)}: {left[key]} versus {right[key]}")
        elif left[key] != right[key]:
            raise ValueError(f"Fit sample count or last available original scan changed at {(*trail, key)}: {left[key]} versus {right[key]}")


def fit_receipts(root, prior, registration, archives):
    new_seal, old_seal = read(root/"selection.json"), read(prior/"selection.json")
    if set(old_seal) != set(new_seal) or len(new_seal) != 45:
        raise ValueError("Must audit all 45 original validation freezes")
    calculated, rows = {}, {}
    for key, signature in new_seal.items():
        new, old = root/key, prior/key
        config, old_config = read(new), read(old)
        calibration = new.parent/"radiometric_calibration.json"
        table = new.parent/"validation_candidates.csv"
        expected = (signature, old_seal[key], config["radiometric_calibration_sha256"], config["validation_sha256"])
        if tuple(map(digest, (new, old, calibration, table))) != expected:
            raise ValueError("Validation selection or calibration bytes changed")
        if config["inputs"]["sensor_paired_canberra_freeze"] != old_seal[key]:
            raise ValueError("Experiment paired to a different validation incumbent")
        if pd.read_csv(table).iloc[0].candidate != config["candidate"]:
            raise ValueError("Saved validation order disagrees with sealed prediction")
        files = [(old.parent/"taf_at_station.joblib", old_config["models"]["taf_at_station.joblib"])]
        files.extend((new.parent/file, hash_) for file, hash_ in sorted(config["models"].items()))
        if any(digest(p) != hash_ for p, hash_ in files):
            raise ValueError("Sealed learner parameters changed")
        incumbent, pooled, segmented = (joblib.load(p) for p, _ in files)
        same = incumbent["regressor"].get_params() == pooled["regressor"].get_params() == segmented["regressor"].get_params()
        if not same or {m["reference"] for m in (incumbent, pooled, segmented)} != {"incumbent_cfs"}:
            raise ValueError("Model type, settings or causal CFS reference changed")
        columns = incumbent["columns"] + ["sensor_"+key for key in registration["retained_satellite_features"]]
        columns += ["sensor_rank_"+key for key in registration["calibration_inputs"]]
        if not pooled["columns"] == segmented["columns"] == columns:
            raise ValueError("Satellite feature arms are not matched")
        recorded = read(calibration)
        cut = recorded["cutoff_utc"]
        if cut != config["train_until_utc"] or cut != old_config["train_until_utc"]:
            raise ValueError("Original chronological fold changed")
        if cut not in calculated:
            calculated[cut] = ranks_before(archives, cut, registration)
        compare_rank_curves(recorded["calibration"], calculated[cut])
        rows[key] = config
    return rows, len(calculated)


def scene_lookup(issues, lag_seconds, age_seconds, clocks):
    def search(by):
        choice = clocks[np.maximum(np.searchsorted(clocks, by-lag_seconds, side="right")-1, 0)]
        return np.where((choice<=by-lag_seconds) & (choice>=by-lag_seconds-age_seconds), choice, -1)
    current = search(issues)
    earlier = search(issues-3600)
    valid_change = (current >= 0) & (earlier >= 0) & (earlier < current) & (current-earlier <= 10800)
    return current, np.where(valid_change, earlier, -1)


def score_case(work):
    root, prior, registration, cfg, archives, yscb, seals, stage, clock, task, product = work
    key = Path(f"gefcom_task_{task:02d}")/product
    control_stage = "" if stage == "original_test" else "official_rolling"
    new_path = root/clock/STAGES[stage]/key
    old_path = prior/clock/control_stage/key
    name = "test_predictions.csv.gz"
    old = pd.read_csv(old_path/name, low_memory=False)
    frame = pd.read_csv(new_path/name, low_memory=False)
    only_predictions = {"point_prediction", "proxy_prediction", "prediction"}
    if not all(frame[k].equals(old[k]) for k in old if k not in only_predictions):
        raise ValueError(f"Scoring row, prior CFS or weather audit field changed: {new_path}")
    if not frame.canberra_frozen_prediction.equals(old.prediction):
        raise ValueError("Previous Canberra control changed")
    for path, seal in ((new_path, seals[0]), (old_path, seals[1])):
        if read(path/"test.json")["selection_sha256"] != seal:
            raise ValueError("A held-out forecast refers to a different selection")
    pred = sum(weight * frame[CANDIDATE_COLUMNS[k]].to_numpy() for k, weight in cfg["weights"].items())
    if not np.allclose(frame.prediction, pred, rtol=0, atol=1.01e-8):
        raise ValueError("Held-out prediction is not the previously frozen weighted combination")
    issue, start, end = (epochs(frame[k]) for k in ROW_KEYS[-3:])
    yscb_seen = np.column_stack([*[epochs(frame[k]) for k in EXTRA["taf"][:-1]], frame[EXTRA["taf"][-1]]])
    if not np.array_equal(independent_taf(issue, start, end, registration["lag"]["fixed_canberra_taf_minutes"], yscb), yscb_seen):
        raise ValueError("Original Canberra issued messages do not reconstruct the common forecast")
    actual = frame.scored.to_numpy() & np.isfinite(frame.observed)
    day = np.zeros(len(frame), dtype=bool)
    ts = pd.to_datetime(start, unit="s", utc=True)
    for zone, coordinate in LOCATIONS.items():
        where = frame.zone.eq(zone).to_numpy()
        day[where] = sun_position(ts[where], 3600, *coordinate)[2] > 0.
    delay_key = "sensitivity_minutes_after_completion" if stage == "delay_sensitivity" else "main_minutes_after_completion"
    lag = registration["lag"][delay_key]
    pad = registration["lag"]["conservative_scan_completion_minutes"]
    audit = read(new_path/"band_audit.json")
    proof = {"forecast_sha256": digest(new_path/name), "prior_canberra_forecast_sha256": digest(old_path/name),
             "observed_rows": int(actual.sum()), "changed_frozen_rows": int((actual & (frame.prediction != old.prediction)).sum()),
             "daylight_rows": int((actual & day).sum()), "satellite_lag_minutes_after_completion": lag}
    if audit["verified_completion_buffer_minutes"] != pad or audit["lag_minutes_after_completion"] != lag:
        raise ValueError("Exported availability rule changed")
    sensor, eligible = {}, {}
    for band in BANDS:
        age = 28*3600 if band == "vis" and product == "d1" else 4*3600
        current, previous = scene_lookup(issue, (pad+lag)*60, age, archives[band][0])
        label_seen = label(current, registration)
        if not (np.array_equal(current, epochs(frame[f"sensor_{band}_scene_utc"]))
                and np.array_equal(previous, epochs(frame[f"sensor_{band}_previous_utc"]))
                and np.array_equal(label_seen, frame[f"sensor_{band}_spacecraft"])):
            raise ValueError("Source archive cannot recreate the exact held-out as-of scene")
        eligible[band], sensor[band] = current >= 0, label_seen == 1
        for k, mask in (('eligible_scored', eligible[band]), ('1r_scored', sensor[band])):
            evidence = int((actual & mask).sum())
            if audit[f"{band}_{k}"] != evidence:
                raise ValueError("Reported source or backup coverage is inconsistent")
            proof[f"{band}_{k}"] = evidence
    none = ~(eligible["ir4"] | eligible["vis"])
    for col in ("prediction", "proxy_prediction", "point_prediction"):
        if not frame[col][none].equals(old.prediction[none]):
            raise ValueError("Satellite forecast changed with neither band available")
    predictions = frame[["prediction", "canberra_frozen_prediction", "proxy_prediction", "point_prediction", "operational_prediction"]].to_numpy()
    sq = ((predictions-frame.observed.to_numpy()[:,None])/frame.capacity.to_numpy()[:,None])**2
    if not np.isfinite(sq[actual]).all():
        raise ValueError("Candidate missing a point within original score mask")
    months = ts.tz_convert("Australia/Sydney" if clock == "local" else "UTC").strftime("%Y-%m")
    scope = {"official_all": actual, "eligible_daylight": actual & day & ~none,
             "input_mtsat_1r_daylight": actual & day & (sensor["ir4"] | sensor["vis"]),
             "visible_mtsat_1r_daylight": actual & day & sensor["vis"]}
    result = []
    for name, mask in scope.items():
        proof[name] = int(mask.sum())
        selected = pd.DataFrame(sq[mask], columns=MODELS).assign(zone=frame.zone.to_numpy()[mask], month=months[mask])
        group = selected.groupby(["zone", "month"])
        acc = 100*(1-np.sqrt(group.mean()))
        acc["points"] = group.size()
        if name == "official_all" and abs(acc.satellite_frozen.groupby("zone").mean().mean()-read(new_path/"audit.json")["rmse_accuracy"]) > 1e-5:
            raise ValueError("Independent station/month grade differs from workbook score rule")
        result.extend(acc.reset_index().assign(stage=stage, task=task, clock=clock, product=product, scope=name).to_dict("records"))
    return f"{stage}/{clock}/{product}/{task}", proof, result


def summary(table):
    draws = (np.random.default_rng(114).integers(0,15,(10000,5,1))+np.arange(3))%15
    draws = draws.reshape(10000,15)
    all_results = []
    for (stage, clock, product, scope), rows in table.groupby(["stage", "clock", "product", "scope"], sort=False):
        monthly = rows.groupby(["task", "zone"])[list(MODELS)].mean().groupby("task").mean()
        result = {"stage": stage, "clock": clock, "product": product, "scope": scope, "months": len(monthly),
                  "observed": int(rows.points.sum()), "score": monthly.mean().to_dict(),
                  "months_at_95": int(monthly.satellite_frozen.ge(95).sum()), "paired": {}}
        for a, b in DELTAS:
            delta = monthly[a]-monthly[b]
            interval = None
            if len(delta) >= 6:
                sample = delta.reindex(range(1,16)).to_numpy()[draws]
                sample = sample[np.isfinite(sample).any(axis=1)]
                interval = np.quantile(np.nanmean(sample, axis=1), [.025,.975]).tolist()
            result["paired"][a+"_minus_"+b] = {"delta_pp": float(delta.mean()), "wins": int(delta.gt(0).sum()),
                                                "95pct_contiguous_3month_block": interval}
        all_results.append(result)
    return all_results


def main(args):
    if (args.root/"run.exit").read_text().strip() != "0":
        raise ValueError("Requires terminal satellite result")
    root, prior = args.root/"run", args.prior
    registration = read(args.root/"registration.json")
    inputs = read(root/"utc/gefcom_task_01/4h/frozen.json")["inputs"]
    reference = replay_ir1_at_stations(args.ir1, args.motion, inputs["motion"])
    archives = {name: archive_input(path, name, inputs, registration, reference)
                for name, path in (("ir4", args.ir4), ("vis", args.vis))}
    freezes, cutoffs = fit_receipts(root, prior, registration, archives)
    seals = tuple(digest(folder/"selection.json") for folder in (root, prior))
    yscb = init_taf(args.canberra)
    work = [(root, prior, registration, freezes[f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"], archives,
             yscb, seals, stage, clock, task, product)
            for stage in STAGES for clock,product in CASES for task in range(1,16)]
    cases, data = {}, []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, proof, records in pool.map(score_case, work):
            cases[key] = proof
            data.extend(records)
            if len(cases)%15 == 0:
                print(key, len(cases), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(data)
    table = args.out/"spacecraft_station_months.csv"
    rows.to_csv(table, index=False, float_format="%.8f")
    scores = summary(rows)
    for result in scores:
        if result["stage"] == "original_test" or result["scope"] != "official_all":
            continue
        aggregate = read(args.root/(result["stage"]+".json"))
        score = next(v["average_rmse_accuracy"]["validation_frozen"] for v in aggregate
                     if v["clock"] == result["clock"] and v["product"] == result["product"])
        if abs(score-result["score"]["satellite_frozen"]) > 1e-6:
            raise ValueError("Final aggregate is inconsistent with independently scored rows")
    choices = {}
    for clock, product in CASES:
        choices[clock+"/"+product] = dict(Counter(cfg["candidate"] for key,cfg in freezes.items()
                                                    if key.startswith(clock+"/") and f"/{product}/" in key))
    report = {"matched_fit_cases":len(freezes), "independently_replayed_distinct_fit_cutoffs":cutoffs,
              "checked_cases":len(cases), "frozen_choices":choices, "new_selection_sha256":seals[0],
              "prior_canberra_selection_sha256":seals[1], "registration_sha256":digest(args.root/"registration.json"),
              "station_month_csv_sha256":digest(table), "cases":cases, "scores":scores}
    (args.out/"spacecraft_paired.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "canberra", "ir1", "motion", "ir4", "vis", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    main(parser.parse_args())

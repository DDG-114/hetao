"""Replay day-ahead Stanford forecasts with analogue days matched by weather trajectory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import coastal_model, mos_model, ndfd_inputs, ndfd_model, point_model, stanford_hourly
from .audit import audit
from .data import sun_position, utc_seconds
from .multiyear import measured_year
from .run import Scoring, file_hash, save_json, save_predictions


CENTERS = np.arange(7, 20, 2)
WEATHER = ("coastal_transmission", "roof_low", "halfmoon_low", "roof_cloud",
           "ndfd_roof", "ndfd_halfmoon", "NAM_cover", "GFS_cover")
ROOF = "roof_amplitude"


def clock(stamp):
    return pd.to_datetime(stamp, unit="s", utc=True).tz_convert(mos_model.TZ)


def weather_fields(source, issue, start, delay):
    station, latest, _, _, _ = mos_model.features(source.inputs.archive, issue, start, 6)
    region, new_cycle, old_cycle = coastal_model.fields(source.region, issue, start, station, 4)
    grid, grid_clock = ndfd_inputs.fields(source.sky, issue, start, station, delay)
    x = pd.concat([region[list(WEATHER[:4]) + [ROOF]],
                   grid[list(WEATHER[4:6]) + ["ndfd_transmission"]],
                   station[list(WEATHER[6:]) + ["sky_transmission"]]], axis=1)
    for key in WEATHER[1:4]:
        x[key] = x[key] / 100
    times = {"analogue_station_cycle_utc": (latest, 6 * 3600),
             "analogue_regional_00_utc": (new_cycle, 4 * 3600),
             "analogue_regional_18_utc": (old_cycle, 4 * 3600),
             "analogue_grid_available_utc": (grid_clock[:, 2], delay * 60)}
    for key, (values, latency) in times.items():
        if np.any((values >= 0) & (values + latency > issue)):
            raise ValueError(f"{key} crossed the forecast issue")
    ratios = x[["coastal_transmission", "ndfd_transmission", "sky_transmission"]].to_numpy()
    weights = np.array([.5, .25, .25])
    valid = np.isfinite(ratios)
    total = valid @ weights
    x["meteorological_transmission"] = np.divide(np.nansum(ratios * weights, axis=1), total,
                                               out=np.full(len(x), np.nan), where=total > 0)
    return x, times


def weighted_segments(hour, amplitude, values):
    kernel = np.maximum(0, 1 - np.abs(hour[..., None] - CENTERS) / 2.5)
    weights = kernel * np.maximum(amplitude[..., None], 0)
    finite = np.isfinite(values)
    numerator = np.einsum("dqb,dqk->dbk", weights, np.where(finite, values, 0))
    total = np.einsum("dqb,dqk->dbk", weights, finite)
    return np.divide(numerator, total, out=np.full_like(numerator, np.nan), where=total >= .15)


def previous_meter(source, issues):
    meta = clock(issues)
    yesterday = utc_seconds(meta.normalize())
    starts = yesterday[:, None] + np.arange(96) * 900
    positions = np.searchsorted(source[0], starts).clip(0, len(source[0]) - 1)
    valid = (starts + 900 <= issues[:, None]) & (source[0][positions] == starts)
    values = np.where(valid, source[1][positions], np.nan)
    local = clock(starts.ravel())
    east, north, up, distance = sun_position(local, 900, 37.427, -122.174)
    tilt, azimuth = np.deg2rad([22.5, 195.])
    incident = up*np.cos(tilt)+(east*np.sin(azimuth)+north*np.cos(azimuth))*np.sin(tilt)
    amplitude = .92*distance*np.where(up>0,.12*np.maximum(up,0.)+
        np.maximum(incident,0.)*np.exp(-.14/np.maximum(up,.03)),0.)
    amplitude = amplitude.reshape(starts.shape)
    hour = ((local.hour * 60 + local.minute + 7.5) / 60).to_numpy().reshape(starts.shape)
    sub = np.where(amplitude > .06, values / np.maximum(amplitude, .06), np.nan)
    recent = weighted_segments(hour, amplitude, np.clip(sub[..., None], -.03, 1.45))[:, :, 0]
    used = (amplitude > .06) & np.isfinite(values)
    latest = np.max(np.where(used, starts + 900, -1), axis=1)
    if np.any(latest > issues):
        raise ValueError("Previous-day power after the prospective issue")
    return recent, latest


def library_meter(data):
    times, values = [], []
    for year in (2018, 2019):
        readings = measured_year(data/f"skippd/raw_pv/{year}_pv_raw.csv", year)
        start = int(pd.Timestamp(f"{year}-01-01", tz=mos_model.TZ).timestamp())
        times.append(start + 900 * np.arange(len(readings)))
        values.append(readings)
    calendar, meter = np.concatenate(times), np.concatenate(values)
    if not np.all(np.diff(calendar) > 0):
        raise ValueError("Overlapping meter years")
    return calendar, meter


def cube(source, meter, issues, delay):
    start = issues[:, None] + 900 + 900 * np.arange(96)
    iso = clock(start.ravel())
    hour = ((iso.hour * 60 + iso.minute + 7.5) / 60).to_numpy().reshape(start.shape)
    x, times = weather_fields(source, np.repeat(issues, 96), start.ravel(), delay)
    amplitude = x[ROOF].to_numpy().reshape(start.shape)
    weather = weighted_segments(hour, amplitude, x[list(WEATHER)].to_numpy().reshape(len(issues), 96, -1))
    recent, latest = previous_meter(meter, issues)
    ratios = x.meteorological_transmission.to_numpy().reshape(start.shape)
    day = clock(issues + 900).dayofyear.to_numpy()
    return {"start": start, "hour": hour, "amplitude": amplitude, "weather": weather, "recent": recent,
            "day": day, "ratios": ratios, "times": times, "latest": latest}


def catalogue(source, meter, cutoff, delay):
    calendar = pd.date_range(pd.Timestamp("2018-08-02", tz=mos_model.TZ), clock([cutoff])[0].normalize(), freq="D")
    issues = utc_seconds(calendar) - 900
    issues = issues[issues + 86400 + 900 <= cutoff]
    ref = cube(source, meter, issues, delay)
    positions = np.searchsorted(meter[0], ref["start"]).clip(0, len(meter[0]) - 1)
    y = np.where(meter[0][positions] == ref["start"], meter[1][positions], np.nan)
    amplitude = ref["amplitude"]
    lit = amplitude > .06
    good = ((np.isfinite(y) & lit).sum(axis=1) >= .85 * lit.sum(axis=1)) & (lit.sum(axis=1) >= 20)
    ratio = np.where(lit, np.clip(y / np.maximum(amplitude, .06), -.03, 1.45), np.nan)
    coordinate = np.stack([ratio, np.clip(ratio - ref["ratios"], -.65, .65)], axis=-1)
    labels = weighted_segments(ref["hour"], amplitude, coordinate)[good]
    weather = ref["weather"][good]
    if good.sum() < 120:
        raise ValueError("Insufficient historical weather and power")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = np.nanstd(weather, axis=0)
    floors = np.array([.09, .12, .12, .12, .09, .09, .11, .11])
    return {"weather": weather, "recent": ref["recent"][good], "day": ref["day"][good],
            "scale": np.fmax(scale, floors), "labels": labels,
            "reference_issues": issues[good], "reference_days": int(good.sum()),
            "training_last_interval_end_utc": int(ref["start"][good].max() + 900)}


def normalized_distance(diff, weights):
    valid = np.isfinite(diff)
    cells = (valid * weights).sum(axis=(1, 2))
    loss = (np.square(np.where(valid, diff, 0)) * weights).sum(axis=(1, 2))
    return np.divide(loss, cells, out=np.full(len(cells), np.inf), where=cells >= 4)


def candidate_predictions(model, ref, baseline):
    result = {"coastal_baseline": baseline.ravel()}
    ref_weather = ref["weather"]
    weather_weights = np.array([1.65, .65, .55, .55, 1., .65, .65, .65])[None, None, :]
    out = {}
    for meter_weight in (0., .30):
        for neighbors in (12, 30):
            for label in ("direct", "correction"):
                out[meter_weight, neighbors, label] = baseline.copy()
    for pos, day_of_year in enumerate(ref["day"]):
        diff = (model["weather"] - ref_weather[pos]) / model["scale"]
        distance = normalized_distance(diff, weather_weights)
        seasonal = np.abs(model["day"] - day_of_year)
        distance += .18 * np.square(np.minimum(seasonal, 366 - seasonal) / 90)
        active = ref["amplitude"][pos] > .025
        if not active.any() or not np.isfinite(distance).any():
            continue
        previous = np.clip((model["recent"] - ref["recent"][pos]) / .28, -4., 4.)
        with_recent = normalized_distance(previous[..., None], np.ones((1, 1, 1)))
        for (meter_weight, neighbors, label), power in out.items():
            rank = distance + meter_weight * np.where(np.isfinite(with_recent), with_recent, 0.)
            selected = np.argsort(rank, kind="stable")[:neighbors]
            selected = selected[np.isfinite(rank[selected])]
            if len(selected) < 5:
                continue
            weights = np.exp(-(rank[selected] - rank[selected].min()) / .7)
            v = model["labels"][selected, :, int(label == "correction")]
            available = np.isfinite(v)
            segment = np.divide(weights @ np.where(available, v, 0), weights @ available,
                                out=np.full(len(CENTERS), np.nan), where=available.sum(axis=0) >= 3)
            support = np.isfinite(segment)
            if support.sum() < 3:
                continue
            shape = np.interp(ref["hour"][pos, active], CENTERS[support], segment[support])
            amplitude = ref["amplitude"][pos, active]
            power[pos, active] = amplitude*shape + (baseline[pos, active] if label == "correction" else 0.)
    for (meter_weight, neighbors, label), power in out.items():
        extra = "weather_and_previous_power" if meter_weight else "weather"
        result[f"{label}_{extra}_{neighbors}"] = np.clip(power.ravel(), -.02, 1.1)
    return pd.DataFrame(result)


def input_signature(a, source):
    return {**source.signed, "analogue_registration": file_hash(a.analogue_registration),
            "model_implementation": file_hash(Path(__file__)),
            "authoritative_coastal_export": file_hash(a.coastal_fit/"test_predictions.csv.gz")}


def first_day(meta):
    first = meta.step <= 96
    ordered = meta.loc[first]
    if len(ordered) == 0 or not np.array_equal(ordered.step.to_numpy().reshape(-1, 96),
                                               np.tile(np.arange(1, 97), (len(ordered)//96, 1))):
        raise ValueError("Incomplete first-day target profile")
    issues = ordered.issue_utc.to_numpy()[::96]
    return first, ordered, issues


def selections(meta, candidates):
    scorer = Scoring(meta)
    ranked = stanford_hourly.select(meta, candidates)
    baseline = candidates.coastal_baseline.to_numpy()
    results = []
    for record in ranked:
        forecast = sum(w * candidates[key].to_numpy() for key, w in record["weights"].items())
        if len(record["weights"]) > 1 and "coastal_baseline" not in record["weights"]:
            continue
        monthly = scorer.metrics(forecast, details=True)
        results.append({**record, "months_above_95": int((monthly.rmse_accuracy >= 95).sum()),
                        "adjusted_quarters": int(np.count_nonzero(np.abs(forecast-baseline) > 1e-9))})
    return results


def run(a):
    source = ndfd_model.Upstream(a)
    signed = input_signature(a, source)
    meter = library_meter(a.data)
    folder = a.output/"skippd_2019/d1"
    folder.mkdir(parents=True, exist_ok=True)
    frozen, scores, archive = (folder/name for name in ("frozen.json", "validation_candidates.csv", "analogues.joblib"))
    days = ["train", "val"] if a.phase == "fit" else ["train", "val", "test"]
    history = source.inputs.upstream.history(days)
    split, mode, delay = ("val", "score", 30) if a.phase == "fit" else ("test", "export", 90 if a.phase == "delay" else 30)
    meta, _, refs = source.build(split, mode, history, delay)
    first, valid, issues = first_day(meta)
    baseline = refs.previous_coastal.to_numpy()
    grid = cube(source, meter, issues, delay)
    np.testing.assert_array_equal(grid["start"].ravel(), valid.target_start_utc)
    if a.phase == "fit":
        if frozen.exists():
            raise FileExistsError(frozen)
        cutoff = utc_seconds(source.inputs.site.time[source.inputs.site.cuts[0]:][:1])[0]
        model = catalogue(source, meter, min(cutoff, issues.min()), delay)
        candidates = candidate_predictions(model, grid, baseline[first].reshape(-1, 96))
        ranked = selections(valid, candidates)
        pd.DataFrame([{k: v for k, v in row.items() if k != "weights"} for row in ranked]).to_csv(scores, index=False)
        joblib.dump(model, archive, compress=3)
        save_json(frozen, {**ranked[0], "inputs": signed, "validation_sha256": file_hash(scores),
                           "models": {archive.name: file_hash(archive)}, "reference_days": model["reference_days"],
                           "training_last_interval_end_utc": model["training_last_interval_end_utc"],
                           "selection_rule": "worst validation month, then monthly mean"})
        print(ranked[0], flush=True)
        return
    cfg = ndfd_model.saved(folder)
    if cfg["inputs"] != signed or cfg["training_last_interval_end_utc"] > issues.min():
        raise ValueError("Analogue inputs changed or training crossed test origin")
    point_model.paired(a.coastal_fit/"test_predictions.csv.gz", meta, baseline)
    issued = pd.to_datetime(meta.issue_utc, unit="s", utc=True)
    for col, delay_minutes in (("station_latest_cycle_utc", 360), ("hourly_radiation_cycle_utc", 240),
                               ("coastal_00utc_cycle", 240), ("coastal_18utc_cycle", 240),
                               ("discussion_issued_utc", 30), ("bias_history_end_utc", 0)):
        if (meta[col] + pd.Timedelta(minutes=delay_minutes) > issued).any():
            raise ValueError(f"Upstream {col} crossed forecast origin")
    model = joblib.load(archive)
    candidates = candidate_predictions(model, grid, baseline[first].reshape(-1, 96))
    pred = baseline.copy()
    pred[first] = sum(w * candidates[key].to_numpy() for key, w in cfg["weights"].items())
    for key, (stamp, _) in grid["times"].items():
        aligned = np.full(len(meta), -1, dtype=np.int64)
        aligned[first] = stamp
        meta[key] = pd.to_datetime(aligned, unit="s", utc=True).where(aligned >= 0)
    last = np.full(len(meta), -1, dtype=np.int64)
    last[first] = np.repeat(grid["latest"], 96)
    meta["analogue_meter_end_utc"] = pd.to_datetime(last, unit="s", utc=True).where(last >= 0)
    root = a.output/"delay90" if a.phase == "delay" else a.output
    dest = root/"skippd_2019/d1"
    dest.mkdir(parents=True, exist_ok=True)
    save_predictions(dest/"test_predictions.csv.gz", meta, pred, source.inputs.site, "d1")
    save_json(dest/"test.json", {**Scoring(valid).metrics(pred[first]), "selection_sha256": file_hash(frozen)})
    checked = audit(root, a.data, "skippd", 1, "d1")
    save_json(dest/"analogue_audit.json", {"previous_reproduced": True, "grid_delay_minutes": delay,
              "scored_points": int(valid.truth.notna().sum()),
              "changed_scored_points": int(np.count_nonzero(valid.truth.notna().to_numpy() &
                  (np.abs(pred[first] - baseline[first]) > 1e-9))),
              "evidence_cutoff_verified": True})
    print(a.phase, checked, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weather", "regional", "flux", "hourly", "incumbent", "previous", "calibrated", "guidance",
                 "discussions", "discussion-fit", "discussion-registration", "coastal", "native-flux",
                 "coastal-fit", "coastal-registration", "ndfd", "registration", "analogue-registration", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--phase", choices=("fit", "test", "delay"), required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

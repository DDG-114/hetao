"""Test if measured pre-issue GOES cloud fields improve Stanford day-ahead forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import day_analogue as day
from . import ndfd_model, point_model
from .audit import audit
from .data import utc_seconds
from .run import Scoring, file_hash, save_json, save_predictions


REGIONS = ("roof_vicinity", "west_offshore", "north_bay", "north_coast", "far_northwest", "south_inland")


class CloudArchive:
    def __init__(self, path):
        records = json.loads(path.read_text())["days"]
        self.scans = {}
        for record in records:
            stamp = pd.Timestamp(record["issue"])
            if stamp.tzinfo is None or stamp.tz_convert(day.mos_model.TZ).strftime("%H:%M") != "23:45":
                raise ValueError("Satellite issue clock must be the prior local 23:45")
            if (stamp.tz_convert(day.mos_model.TZ).date() + pd.Timedelta(days=1)).isoformat() != record["date"]:
                raise ValueError("Satellite catalogue targets a different civil day")
            epoch = int(stamp.timestamp())
            if epoch in self.scans:
                raise ValueError("Repeated issue in satellite catalogue")
            matches = {}
            for minutes, item in record["scans"].items():
                if item is None:
                    continue
                stamps = [pd.Timestamp(item[key]) for key in ("scan_start", "scan_end", "created")]
                if any(stamp.tzinfo is None for stamp in stamps):
                    raise ValueError("Satellite scan times must include their time zone")
                start, end, made = (stamp.timestamp() for stamp in stamps)
                if not start <= end <= made <= epoch - int(minutes) * 60:
                    raise ValueError("Satellite scan was unavailable at its claimed cutoff")
                fractions = np.asarray([item[region]["fraction"] for region in REGIONS], dtype=float)
                if np.any((fractions < 0) | (fractions > 1)):
                    raise ValueError("Invalid fractional cloud coverage")
                matches[int(minutes)] = (int(made), fractions)
            self.scans[epoch] = matches

    def features(self, issues, minutes):
        n = len(REGIONS)
        absent = -1, np.full(n, np.nan)
        values, latest, earlier = [], [], []
        for issue in issues:
            info = self.scans.get(issue, {})
            stamp, recent = info.get(minutes, absent)
            old_stamp, old = info.get(165, absent)
            values.append(np.concatenate((recent, old, recent - old)))
            latest.append(stamp)
            earlier.append(old_stamp)
        return np.asarray(values), np.asarray(latest), np.asarray(earlier)


def design(weather, dates, satellite=None):
    n, bands, _ = weather.shape
    core = weather[:, 1:-1, :]
    finite = np.isfinite(core)
    count = finite.sum(axis=1)
    mean = np.divide(np.nansum(core, axis=1), count, out=np.full_like(core[:, 0], np.nan), where=count > 0)
    daily = np.column_stack([mean, core[:, -1, :] - core[:, 0, :],
                             np.cos(dates * 2 * np.pi / 365.25), np.sin(dates * 2 * np.pi / 365.25)])
    if satellite is not None:
        daily = np.column_stack([daily, satellite])
    local = np.broadcast_to(day.CENTERS[None, :, None], (n, bands, 1))
    return np.concatenate([weather, local, np.repeat(daily[:, None, :], bands, axis=1)], axis=2)


def candidate_forecasts(estimators, ref, satellite, present, baseline):
    out = {"coastal_baseline": baseline.ravel()}
    for name, estimator in estimators.items():
        enhanced = name.startswith("satellite_")
        x = design(ref["weather"], ref["day"], satellite if enhanced else None)
        ratios = estimator.predict(x.reshape(-1, x.shape[-1])).reshape(x.shape[:2])
        adjustment = baseline.copy()
        for i, row in enumerate(ratios):
            if present[i]:
                effect = np.interp(ref["hour"][i], day.CENTERS, row) * ref["amplitude"][i]
                estimate = baseline[i] + effect if name.endswith("_residual") else effect
                adjustment[i] = np.where(ref["amplitude"][i] > .025, estimate, baseline[i])
        out[name] = np.clip(adjustment.ravel(), -.02, 1.1)
    return pd.DataFrame(out)


def estimators(catalogue, satellites):
    sat, latest, earlier = satellites.features(catalogue["reference_issues"], 45)
    present = (latest >= 0) & (earlier >= 0)
    if present.sum() < 120:
        raise ValueError("Too few common cloud-mask and meter training days")
    plain = design(catalogue["weather"], catalogue["day"])
    enhanced = design(catalogue["weather"], catalogue["day"], sat)
    valid = present[:, None] & (np.isfinite(plain).sum(axis=2) >= 6)
    model_map = {}
    for name, x in (("weather", plain), ("satellite", enhanced)):
        for label, j in (("direct", 0), ("residual", 1)):
            y = catalogue["labels"][:, :, j]
            good = np.isfinite(y) & valid
            estimator = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=10, min_samples_leaf=36,
                                                       l2_regularization=9, learning_rate=.045,
                                                       early_stopping=False, random_state=114)
            estimator.fit(x[good], y[good])
            model_map[f"{name}_{label}"] = estimator
    return model_map, int(present.sum())


def run(a):
    source = ndfd_model.Upstream(a)
    meter = day.library_meter(a.data)
    satellites = CloudArchive(a.satellites)
    signed = {**day.input_signature(a, source), "satellite_catalogue": file_hash(a.satellites),
              "satellite_registration": file_hash(a.satellite_registration), "satellite_method": file_hash(Path(__file__))}
    folder = a.output/"skippd_2019/d1"
    folder.mkdir(parents=True, exist_ok=True)
    freeze, table, package = (folder/name for name in ("frozen.json", "validation_candidates.csv", "model.joblib"))
    fit = a.phase == "fit"
    split, mode = ("val", "score") if fit else ("test", "export")
    history = source.inputs.upstream.history(["train", "val"] if fit else ["train", "val", "test"])
    minutes = 90 if a.phase == "delay" else 45
    meta, _, references = source.build(split, mode, history, 30)
    idx, first, issues = day.first_day(meta)
    baseline = references.previous_coastal.to_numpy()
    ref = day.cube(source, meter, issues, 30)
    np.testing.assert_array_equal(ref["start"].ravel(), first.target_start_utc)
    sat, latest, earlier = satellites.features(issues, minutes)
    present = (latest >= 0) & (earlier >= 0)
    if fit:
        if freeze.exists():
            raise FileExistsError(freeze)
        cutoff = utc_seconds(source.inputs.site.time[source.inputs.site.cuts[0]:][:1])[0]
        catalogue = day.catalogue(source, meter, min(cutoff, issues.min()), 30)
        models, train_days = estimators(catalogue, satellites)
        choices = candidate_forecasts(models, ref, sat, present, baseline[idx].reshape(-1, 96))
        ranked = day.selections(first, choices)
        comparison = next(row["candidate"].split()[0] for row in ranked
                          if len(row["weights"]) == 1 and next(iter(row["weights"])).startswith("satellite_"))
        joblib.dump(models, package, compress=3)
        pd.DataFrame([{k:v for k,v in row.items() if k != "weights"} for row in ranked]).to_csv(table, index=False)
        save_json(freeze, {**ranked[0], "satellite_ablation_candidate": comparison, "inputs": signed,
                  "validation_sha256": file_hash(table), "models": {package.name: file_hash(package)},
                  "common_training_days": train_days, "training_last_interval_end_utc": catalogue["training_last_interval_end_utc"]})
        print(ranked[0], comparison, flush=True)
        return
    cfg = ndfd_model.saved(folder)
    if cfg["inputs"] != signed or cfg["training_last_interval_end_utc"] > issues.min():
        raise ValueError("Changed input since validation or training crosses test issue")
    point_model.paired(a.coastal_fit/"test_predictions.csv.gz", meta, baseline)
    base_issue = pd.to_datetime(meta.issue_utc, unit="s", utc=True)
    for key, hours in (("station_latest_cycle_utc", 6), ("hourly_radiation_cycle_utc", 4),
                       ("coastal_00utc_cycle", 4), ("coastal_18utc_cycle", 4),
                       ("discussion_issued_utc", .5), ("bias_history_end_utc", 0)):
        if (meta[key] + pd.Timedelta(hours=hours) > base_issue).any():
            raise ValueError(f"Availability changed for {key}")
    all_predictions = candidate_forecasts(joblib.load(package), ref, sat, present, baseline[idx].reshape(-1, 96))
    pred = baseline.copy()
    pred[idx] = sum(w * all_predictions[key].to_numpy() for key, w in cfg["weights"].items())
    for key, stamps in (("goes_recent_created_utc", latest), ("goes_earlier_created_utc", earlier)):
        aligned = np.full(len(meta), -1, dtype=np.int64)
        aligned[idx] = np.repeat(stamps, 96)
        meta[key] = pd.to_datetime(aligned, unit="s", utc=True).where(aligned >= 0)
    root = a.output/"delay90" if a.phase == "delay" else a.output
    dest = root/"skippd_2019/d1"
    dest.mkdir(parents=True, exist_ok=True)
    save_predictions(dest/"test_predictions.csv.gz", meta, pred, source.inputs.site, "d1")
    scorer = Scoring(first)
    save_json(dest/"test.json", {**scorer.metrics(pred[idx]), "selection_sha256": file_hash(freeze)})
    checked = audit(root, a.data, "skippd", 1, "d1")
    compared = cfg["satellite_ablation_candidate"]
    names = {"coastal_baseline": "原七地云量和辐射", compared: "同一回归加入卫星",
             compared.replace("satellite_", "weather_"): "同一回归仅用天气预报"}
    pd.concat([scorer.metrics(all_predictions[key], details=True).assign(method=label)
               for key,label in names.items()]).to_csv(dest/"matched_weather_and_satellite.csv", index=False)
    table = first[["issue_utc", "target_start_utc", "step"]].copy()
    for key in names:
        table[key] = all_predictions[key].to_numpy() * 30
    table["observed"] = first.truth * 30
    table.to_csv(dest/"ablation_predictions.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    save_json(dest/"satellite_audit.json", {"delay_minutes": minutes,
              "common_scored_points": int((first.truth.notna().to_numpy() & np.repeat(present, 96)).sum()),
              "forecast_satellite_issues": int(present.sum()), "raw_truth_and_forecast_clock_verified": True,
              "upstream_forecast_reproduced": True})
    print(a.phase, checked, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weather", "regional", "flux", "hourly", "incumbent", "previous", "calibrated", "guidance",
                 "discussions", "discussion-fit", "discussion-registration", "coastal", "native-flux", "coastal-fit",
                 "coastal-registration", "ndfd", "registration", "analogue-registration", "satellite-registration",
                 "satellites", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--phase", choices=("fit", "test", "delay"), required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

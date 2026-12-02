"""Test as-issued NOAA shortwave radiation on all three GEFCom station locations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from . import gefcom_flux_inputs
from .gefcom_flux_inputs import FluxInputs, ShortwaveArchive, verify_flux
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from open_solar import civil_day, civil_weather_model, jma_cycles, operational_model, radar_area, radar_model, sixhour_weather
from open_solar.airport import AirportReports
from open_solar.audit import audit
from open_solar.cfs_model import RegionalForecast
from open_solar.cloud_motion import CloudArchive, SatelliteInputs
from open_solar.contest_replay import contest_sites
from open_solar.data import load_sites, sun_position
from open_solar.features import finite_or, product, windows
from open_solar.jma_inputs import JapanForecast, cloud_transmission
from open_solar.panel import panel_irradiance
from open_solar.panel_model import load_spec, verify_observation_times
from open_solar.radar_model import RadarInputs, preceding
from open_solar.run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions
from open_solar.satellite import LAT, LON
from open_solar.satellite_model import paired, predecessors

# Golestaneh et al., accepted author manuscript, Table I, DOI 10.1016/j.apenergy.2016.05.025.
LOCATION = {
    1: (-(35 + 16/60 + 30/3600), 149 + 6/60 + 49/3600),
    2: (-(35 + 23/60 + 32/3600), 149 + 4/60 + 1/3600),
    3: (-(35 + 32/60), 149 + 9/60),
}
CASES = (("utc", "4h"), ("utc", "d1"), ("local", "d1"))


class PointInputs:
    def __init__(self, original, forecast, grid, cloud):
        self.original, self.forecast, self.cloud = original, forecast, cloud
        self.base = original.prior.area.base
        s = self.base.s
        lat, lon = LOCATION[s.zone]
        y, x = grid
        distance = (y - lat)**2 + ((x - lon)*np.cos(np.deg2rad(lat)))**2
        self.cells = np.argsort(distance, kind="stable")[:9]
        nearby = np.argsort(distance, kind="stable")[:4]
        self.weights = np.where(distance[nearby] > 1e-10, 1/np.maximum(distance[nearby], 1e-10), 1e10)
        self.weights /= self.weights.sum()
        row, col = int(np.argmin(abs(LAT-lat))), int(np.argmin(abs(LON-lon)))
        self.image_cells = [(row, col)]
        east, north, up, factor = sun_position(s.time, s.step, lat, lon)
        day = np.asarray(s.time.dayofyear)
        toa = 1361*factor*np.maximum(up, 0)
        ghi = toa*np.exp(-.14/np.maximum(up, .03))
        self.potential = panel_irradiance(np.column_stack((east, north, up)), day, s.zone, ghi, 298.15, 2.)[0]
        self.sun_up = up
        first = (np.arange(len(s.time)) < s.cuts[0]) & np.isfinite(s.power) & (self.potential > .09)
        ratios = s.power / np.maximum(self.potential, .04)
        scale = np.quantile(ratios[first], .89)
        self.clear = np.zeros_like(self.potential)
        for morning in (True, False):
            side = (east > 0) == morning
            knots = np.arange(.08, 1.01, .08)
            gains = []
            for knot in knots:
                local = first & side & (np.abs(up - knot) < .085)
                gains.append(np.quantile(ratios[local], .89) if local.sum() >= 28 else scale)
            self.clear[side] = self.potential[side]*np.interp(up[side], knots, gains)
        self.clear = self.clear.clip(0., 1.1)

    def build(self, name, split, mode):
        meta, x, refs = self.original.build(name, split, mode)
        issue, target, _ = windows(self.base.s, name, split, mode)
        now, midpoint = self.base.unix[issue], self.base.unix[target]+1800
        weather, cycle, received = self.forecast.lookup(now, midpoint, self.cells)
        earlier, old_cycle, old_received = self.forecast.lookup(now-21600, midpoint, self.cells)
        ir, _, transport, scan = self.cloud.features(now, midpoint, self.image_cells, 90)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            transmission = cloud_transmission(weather)
            old_transmission = cloud_transmission(earlier)
            centre = transmission[:, :4] @ self.weights
            former = old_transmission[:, :4] @ self.weights
            average = np.nanmean(transmission, axis=1)
            spread = np.nanstd(transmission, axis=1)
        point = {f"point_{key}": weather[:, :4, j] @ self.weights for j, key in enumerate(jma_cycles.NAMES)}
        point.update(point_transmission=centre, point_cloud_spread=spread, point_regional=average,
                     point_weather_revision=centre-former, point_clear=self.clear[target],
                     point_clear_difference=self.clear[target]-self.base.clear_panel[target],
                     point_elevation=self.sun_up[target], point_transport=transport)
        point.update({f"point_{key}": value for key, value in ir.items()})
        refs["point_physics"] = np.clip(finite_or(self.clear[target]*centre, refs.operational_physics), -.02, 1.1)
        x = pd.concat([x, pd.DataFrame(point, index=x.index, dtype=np.float32)], axis=1)
        for key, stamps in (("point_cycle_utc", cycle), ("point_received_utc", received),
                            ("point_old_cycle_utc", old_cycle), ("point_old_received_utc", old_received),
                            ("point_scene_utc", scan)):
            meta[key] = pd.to_datetime(stamps, unit="s", utc=True).where(stamps >= 0)
        return meta, x, refs


def grouped(args, tasks, zone, name, official):
    group = f"gefcom_task_{tasks:02d}"
    rel = Path(group) / name
    key = str(rel / "frozen.json")
    original = args.original / zone / rel
    ops_spec = operational_model.spec_check(args.original, f"{zone}/{key}", 60)
    sites, raw_meter, clock = contest_sites(args.data, tasks) if official else (
        load_sites(args.data, "gefcom", tasks), args.data/f"gefcom2014_solar/Solar/Task {tasks}/train{tasks}.csv", None)
    seals = [json.loads((p/"selection.json").read_text()) for p in (args.prior_jma, args.panel, args.cfs)]
    specs, signed = predecessors(args, group, name, seals, fingerprint(args, tasks))
    satellite = operational_model.spec_check(args.previous_sat, key, 45)
    radar = operational_model.spec_check(args.area, key, 45)
    local = operational_model.spec_check(args.two_fit, key, 15) if zone == "local" else None
    provenance = {
        "four_cycles": file_hash(args.four_weather), "two_cycles": file_hash(args.two_weather),
        "four_source": file_hash(args.four_source), "two_source": file_hash(args.two_source),
        "area_fit": file_hash(args.area/key), "registration": file_hash(args.ops_registration),
        "product": name, "clock": zone, "two_fit": file_hash(args.two_fit/key) if local else None,
    }
    if any(ops_spec["inputs"].get(k) != value for k, value in {**signed, **provenance}.items()):
        raise ValueError("The original six-hour model inputs differ from the freeze")
    point_seal = file_hash(args.point_model/"selection.json")
    cfs_source = json.loads(args.flux_manifest.read_text())
    exact = {**provenance, "point_seal": point_seal, "flux_archive": cfs_source["sha256"],
             "flux_inputs_code": file_hash(Path(gefcom_flux_inputs.__file__)),
             "flux_manifest": file_hash(args.flux_manifest), "primary_delay": args.delay_hours, "point_code": file_hash(Path(__file__)), "point_registration": file_hash(args.registration),
             "baseline_model": file_hash(original/"frozen.json"), "baseline_seal": file_hash(args.original/"selection.json"),
             "radar": file_hash(args.echo), "motion": file_hash(args.motion), "japanese": file_hash(args.jma)}
    return sites, raw_meter, clock, rel, exact, specs, satellite, radar, local, ops_spec


def add_references(x, refs, baseline, anchor):
    refs["six_hour"] = baseline(x, refs)
    refs["exact_location"] = anchor(x, refs)


def fit(folder, inputs, name, baseline, signed, anchor):
    tr, x, refs = combine(inputs, name, "train", "train")
    va, vx, vr = combine(inputs, name, "val", "score")
    cutoff = inputs[0].base.unix[inputs[0].base.s.cuts[0]]
    available = va.issue_utc.to_numpy() >= cutoff
    if tr.target_start_utc.max()+3600 > cutoff or not available.any():
        raise ValueError("Points cross a chronological boundary")
    add_references(x, refs, baseline, anchor)
    add_references(vx, vr, baseline, anchor)
    first, stop = product(inputs[0].base.s, name)[1:]
    weight = np.where((tr.step > first) & (tr.step <= stop), 1., .18)
    ordinary = [key for key in x if key.startswith(("six_", "extended_", "ir_", "array_")) or key in
                ("zone", "lead_hours", "clear", "sun_up", "sun_east", "sun_north", "recent", "p_lag0",
                 "wx_VAR169", "wx_transmission", "clock_sin", "clock_cos")]
    precise = [key for key in x if key.startswith("point_")]
    fields = [key for key in x if key.startswith("flux_")]
    models = {}
    predicted = vr[["six_hour", "exact_location"]].copy()
    for key, columns, ref in (
        ("proxy", ordinary, "operational_physics"),
        ("point", ordinary+precise, "operational_physics"),
        ("point_cfs", ordinary+precise+fields, "cfs_shortwave"),
        ("cfs_residual", ordinary+precise+fields, "exact_location"),
    ):
        reg = HistGradientBoostingRegressor(max_iter=165, max_leaf_nodes=19, learning_rate=.05,
            min_samples_leaf=45, l2_regularization=8., max_bins=127, early_stopping=False, random_state=114)
        reg.fit(x[columns], tr.truth - refs[ref], sample_weight=weight)
        models[key] = {"regressor": reg, "columns": columns, "reference": ref}
        predicted[key] = model_prediction(models[key], vx, vr)
    ranked = choose(predicted.loc[available], Scoring(va.loc[available]), name)
    chosen = ranked[0]
    weights = chosen["weights"]
    hashes = {}
    for key, model in models.items():
        # Retain the matched direct-model arms as frozen controls.
        if key in weights or key in ("point", "proxy", "point_cfs"):
            path = folder/(key+".joblib")
            joblib.dump(model, path, compress=2)
            hashes[path.name] = file_hash(path)
    table = folder/"validation_candidates.csv"
    pd.DataFrame([{k: v for k, v in row.items() if k != "weights"} for row in ranked]).to_csv(table, index=False)
    save_json(folder/"frozen.json", {**chosen, "inputs": signed, "models": hashes,
        "train_until_utc": int(cutoff), "validation_rows": int(available.sum()), "validation_sha256": file_hash(table)})
    print(folder, name, chosen["candidate"], flush=True)


def predict(args, task, zone, name, config, baseline, sites, inputs, meter, benchmark, rel, anchor):
    source_branch = "official_rolling" if args.phase in ("official", "delay") else ""
    branch = "delay_sensitivity" if args.phase == "delay" else source_branch
    folder = args.output/zone/rel
    basin = args.output/zone/branch
    dest = basin/rel
    dest.mkdir(parents=True, exist_ok=True)
    meta, x, refs = combine(inputs, name, "test", "export")
    add_references(x, refs, baseline, anchor)
    old = args.original/zone/source_branch/rel/"test_predictions.csv.gz"
    paired(old, meta, refs.six_hour.to_numpy(), 1.)
    point_old = args.point_model/zone/source_branch/rel/"test_predictions.csv.gz"
    paired(point_old, meta, refs.exact_location.to_numpy(), 1.)
    prediction = civil_weather_model.ensemble(folder, config, x, refs)
    for key in ("proxy", "point", "point_cfs"):
        meta[key+"_prediction"] = model_prediction(joblib.load(folder/(key+".joblib")), x, refs)
    meta["operational_prediction"] = refs.six_hour
    meta["frozen_point_prediction"] = refs.exact_location
    save_predictions(dest/"test_predictions.csv.gz", meta, prediction, sites[0], name)
    first, stop = product(sites[0], name)[1:]
    keep = (meta.step > first) & (meta.step <= stop)
    summary = Scoring(meta[keep])
    score = summary.metrics(prediction[keep])
    save_json(dest/"test.json", {**score, "baseline": summary.metrics(refs.six_hour[keep]),
               "proxy": summary.metrics(meta.proxy_prediction[keep]), "point": summary.metrics(meta.point_prediction[keep]),
               "point_cfs": summary.metrics(meta.point_cfs_prediction[keep]),
               "exact_location": summary.metrics(refs.exact_location[keep]),
               "selection_sha256": file_hash(args.output/"selection.json"), "meter_sha256": file_hash(meter),
               "benchmark_sha256": file_hash(benchmark) if benchmark else None})
    if zone == "local":
        verified = civil_day.verify(dest, meter, file_hash(args.output/"selection.json"), file_hash(args.registration))
    else:
        verified = audit(basin, args.data, "gefcom", task, name, truth_csv=meter)
    verify_observation_times(dest, 60)
    radar_model.verify(dest, 30)
    operational_model.check_times(dest, old)
    frame = pd.read_csv(dest/"test_predictions.csv.gz", low_memory=False)
    origin = pd.to_datetime(frame.issue_utc, format="mixed", utc=True)
    counts = {}
    for lead, prefix in ((0, "point_"), (6, "point_old_")):
        a, b = (pd.to_datetime(frame[prefix+suffix], format="mixed", utc=True)
                for suffix in ("cycle_utc", "received_utc"))
        limit = origin - pd.Timedelta(hours=lead)
        if not a.isna().equals(b.isna()) or (a+pd.Timedelta(hours=6) > limit).any() or (b > limit).any() or (b < a).any():
            raise ValueError("Point weather publication would cross forecast issue")
        counts[prefix+"scored"] = int((a.notna() & frame.scored & frame.observed.notna()).sum())
    actual_delay = args.sensitivity_hours if args.phase == "delay" else args.delay_hours
    flux_checks = verify_flux(frame, origin, actual_delay)
    scan = pd.to_datetime(frame.point_scene_utc, format="mixed", utc=True)
    if (scan+pd.Timedelta(minutes=90) > origin).any():
        raise ValueError("Point cloud image crosses forecast issue")
    save_json(dest/"point_audit.json", {**counts, **flux_checks, "cfs_delay_hours": actual_delay,
               "frozen_point_predictions_match": True, "frozen_point_prediction_sha256": file_hash(point_old), "scored_satellite": int((scan.notna() & frame.scored & frame.observed.notna()).sum()),
               "location": LOCATION, "parent_prediction_sha256": file_hash(old), "parent_points_match": True})
    print(task, zone, name, args.phase, verified["rmse_accuracy"], flush=True)


def task_run(job):
    args, task = job
    args.dataset = "gefcom"
    args.coverage = "calendar"
    cfs, air, jp = RegionalForecast(args.archive), AirportReports(args.airport), JapanForecast(args.jma)
    cloud, areas = CloudArchive(args.motion), radar_area.AreaArchive(args.echo)
    two, four = jma_cycles.CycleArchive(args.two_weather), sixhour_weather.Forecast(args.four_weather)
    with np.load(args.four_weather) as weather:
        grid = weather["lat"], weather["lon"]
    shortwave = ShortwaveArchive(args.flux_dataset, args.flux_manifest)
    group = f"gefcom_task_{task:02d}"
    with threadpool_limits(limits=args.threads):
        for zone, name in CASES:
            pack = grouped(args, task, zone, name, args.phase in ("official", "delay"))
            sites, meter, clock, rel, signed, specs, sat, area, local, ops = pack
            point_folder = args.point_model/zone/rel
            point_spec = operational_model.spec_check(args.point_model, f"{zone}/{rel}/frozen.json", 45)
            signed["point_freeze"] = file_hash(point_folder/"frozen.json")
            predictors = []
            for site, cfs_cells, jma_cells, ir_cells in zip(sites, specs[2]["grid_indices"], specs[0]["cells"], sat["cells"]):
                ir = SatelliteInputs(site, sites, cfs, cfs_cells, air, jp, jma_cells, cloud, ir_cells, 90)
                extended = civil_weather_model.CivilWeatherInputs(RadarInputs(ir, areas, 30), two, jma_cells)
                if zone == "utc":
                    extended.area.base.s = site
                anchor = operational_model.OperationalInputs(extended, four, jma_cells)
                point = PointInputs(anchor, four, grid, cloud)
                delay = args.sensitivity_hours if args.phase == "delay" else args.delay_hours
                predictors.append(FluxInputs(point, shortwave, LOCATION, delay))

            def baseline(x, refs):
                refs["previous_satellite"] = preceding(args, group, name, x, refs, specs, sat)
                area_y = civil_weather_model.ensemble(args.area/rel, area, x, refs)
                if local:
                    refs["previous_civil"] = area_y
                    area_y = civil_weather_model.ensemble(args.two_fit/rel, local, x, refs)
                refs["incumbent"] = area_y
                return civil_weather_model.ensemble(args.original/zone/rel, ops, x, refs)

            def previous_point(x, refs):
                return civil_weather_model.ensemble(point_folder, point_spec, x, refs)

            folder = args.output/zone/rel
            folder.mkdir(parents=True, exist_ok=True)
            frozen = folder/"frozen.json"
            if args.phase == "fit" and not frozen.exists():
                fit(folder, predictors, name, baseline, signed, previous_point)
                continue
            config = load_spec(folder, "models")
            if config["inputs"] != signed or config["validation_sha256"] != file_hash(folder/"validation_candidates.csv"):
                raise ValueError("The point-weather model or validation data changed")
            if args.phase == "fit":
                continue
            lock = json.loads((args.output/"selection.json").read_text())
            if len(lock) != 45 or lock[str(frozen.relative_to(args.output))] != file_hash(frozen):
                raise ValueError("All choices must be sealed before scoring")
            predict(args, task, zone, name, config, baseline, sites, predictors, meter, clock, rel, previous_point)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "airport", "regional", "cfs", "panel", "panel-registration", "jma",
                 "prior-jma", "jma-registration", "motion", "raw-images", "previous-sat", "area",
                 "area-registration", "echo", "area-source", "two-fit", "two-weather", "two-source",
                 "two-registration", "four-weather", "four-source", "registration", "ops-registration",
                 "original", "point-model", "flux-dataset", "flux-manifest", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--phase", required=True, choices=("fit", "seal", "test", "official", "delay"))
    parser.add_argument("--delay-hours", type=int, default=12)
    parser.add_argument("--sensitivity-hours", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(1,16)))
    args = parser.parse_args()
    if not 12 <= args.delay_hours <= args.sensitivity_hours:
        parser.error("Use at least 12 hours of archive delivery delay")
    if args.phase == "seal":
        keys = [f"{zone}/gefcom_task_{t:02d}/{name}/frozen.json" for t in range(1,16) for zone, name in CASES]
        save_json(args.output/"selection.json", {key: file_hash(args.output/key) for key in keys})
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(task_run, ((args, task) for task in args.tasks)))

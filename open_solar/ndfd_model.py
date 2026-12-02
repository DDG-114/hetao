"""Evaluate operational forecaster-edited sky cover at Stanford against the frozen coastal forecasts."""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import cloud_bounds, coastal_flux, coastal_model, coastal_weather, discussion, discussion_model, mos_model, ndfd, ndfd_inputs, point_model
from .audit import audit
from .data import utc_seconds
from .run import Scoring, file_hash, save_json, save_predictions
from .stanford_hourly import select


def saved(folder):
    obj = json.loads((folder/"frozen.json").read_text())
    if (file_hash(folder/"validation_candidates.csv") != obj["validation_sha256"]
            or any(file_hash(folder/name) != checksum for name, checksum in obj["models"].items())):
        raise ValueError(f"Source validation choices have changed in {folder}")
    return obj


class Upstream:
    def __init__(self, a):
        self.args = a
        self.discussion_model = saved(a.discussion_fit)
        self.coastal_model = saved(a.coastal_fit)
        previous = copy(a)
        previous.registration = a.coastal_registration
        common = mos_model.signature(previous)
        disc = {**common, "registration":file_hash(a.discussion_registration),
                "discussion_code":file_hash(Path(discussion.__file__)), "model_code_discussion":file_hash(Path(discussion_model.__file__)),
                "meter_clock_code":file_hash(Path(cloud_bounds.__file__)), "bulletins":file_hash(a.discussions/"bulletins.json"),
                "bulletin_inventory":file_hash(a.discussions/"source.json")}
        coastal = {**common, "discussion_fit":file_hash(a.discussion_fit/"frozen.json"),
                   "coastal":file_hash(a.coastal/"stanford_coastal.npz"), "coastal_source":file_hash(a.coastal/"source.json"),
                   "flux_source":file_hash(a.native_flux/"source.json"), "native_flux":file_hash(a.native_flux/"stanford_coastal_flux.npz"),
                   "coastal_reader":file_hash(Path(coastal_weather.__file__)), "shortwave_reader":file_hash(Path(coastal_flux.__file__)),
                   "point_functions":file_hash(Path(point_model.__file__)), "model":file_hash(Path(coastal_model.__file__))}
        if self.discussion_model["inputs"] != disc or self.coastal_model["inputs"] != coastal:
            raise ValueError("The original discussion or subsequent regional model inputs have changed")
        self.signed = {**coastal, "coastal_selection":file_hash(a.coastal_fit/"frozen.json"),
                       "ndfd_registration":file_hash(a.registration), "ndfd_source":file_hash(a.ndfd/"source.json"),
                       "ndfd_raw":file_hash(a.ndfd/"stanford_ndfd.npz"), "ndfd_fetch_code":file_hash(Path(ndfd.__file__)),
                       "ndfd_inputs_code":file_hash(Path(ndfd_inputs.__file__)), "ndfd_model_code":file_hash(Path(__file__))}
        source = json.loads((a.ndfd/"source.json").read_text())
        if source["code_sha256"] != self.signed["ndfd_fetch_code"]:
            raise ValueError("NDFD extraction code differs from its manifest")
        self.region = coastal_weather.CoastalArchive(a.coastal)
        coastal_flux.attach(self.region, a.native_flux)
        self.sky = ndfd_inputs.GridSky(a.ndfd)
        self.inputs = mos_model.Inputs(a)
        self.bulletins = discussion.Discussions(a.discussions)
        self.coastal_weights = {k[:-7]:joblib.load(a.coastal_fit/k) for k in self.coastal_model["models"]}

    def build(self, split, mode, history, delay):
        meta, wx, refs = coastal_model.make(self.args, self.inputs, self.region, self.bulletins, self.discussion_model,
                                           split, mode, history, 4)
        regional = coastal_model.predictions(wx, refs, self.coastal_weights)
        baseline = sum(w * regional[name].to_numpy() for name, w in self.coastal_model["weights"].items())
        refs["previous_coastal"] = baseline
        x, times = ndfd_inputs.fields(self.sky, meta.issue_utc.to_numpy(), meta.target_start_utc.to_numpy(), wx, delay)
        for key in ("coastal_transmission", "prior_shortwave", "roof_low", "roof_cloud", "coast_cloud_gradient"):
            x[key] = wx[key]
        x["coastal_power"] = baseline
        for j, name in enumerate(("ndfd_wmo_utc", "ndfd_reference_utc", "ndfd_available_utc")):
            meta[name] = pd.to_datetime(times[:, j], unit="s", utc=True).where(times[:, j] >= 0)
        return meta, x, refs


def predictions(x, refs, models):
    old = refs.previous_coastal.to_numpy()
    difference = x.ndfd_transmission.to_numpy() - x.prior_shortwave.to_numpy()
    physical = old + .5 * x.roof_amplitude.to_numpy() * difference
    choices = pd.DataFrame({"previous_coastal":old,
                            "issued_grid_physics":np.where(np.isfinite(physical), np.clip(physical, -.02, 1.1), old)})
    have = x.ndfd_roof.notna().to_numpy()
    for name, model in models.items():
        base = x.ndfd_physics.to_numpy() if model["direct"] else old
        estimate = base + model["learner"].predict(x[model["columns"]])
        choices[name] = np.where(have, np.clip(estimate, -.02, 1.1), old)
    return choices


def fit(folder, src, threads):
    if (folder/"frozen.json").exists():
        raise FileExistsError(folder/"frozen.json")
    history = src.inputs.upstream.history(["train", "val"])
    meta, x, refs = src.build("train", "train", history, 30)
    vm, vx, vr = src.build("val", "score", history, 30)
    weather, power, when = cloud_bounds.historical(src.inputs.archive, src.args.data)
    _, unique = np.unique(when, return_index=True)
    unique = unique[when[unique] >= src.sky.issued.min()]
    weather, power, when = weather.iloc[unique].reset_index(drop=True), power[unique], when[unique]
    midnight = utc_seconds(pd.to_datetime(when, unit="s", utc=True).tz_convert(mos_model.TZ).normalize())
    past, _ = ndfd_inputs.fields(src.sky, midnight-900, when, weather, 30)
    first = meta.step <= 96
    both = pd.concat([past, x.loc[first, past.columns]], ignore_index=True)
    target = np.r_[power, meta.loc[first, "truth"].to_numpy()]
    good = both.ndfd_roof.notna() & np.isfinite(target)
    reg = CatBoostRegressor(iterations=430, depth=6, learning_rate=.048, l2_leaf_reg=9., random_seed=114,
                            thread_count=threads, verbose=False, allow_writing_files=False)
    reg.fit(both.loc[good], target[good] - both.loc[good, "ndfd_physics"].to_numpy())
    recent = first & x.ndfd_roof.notna() & meta.truth.notna()
    adjustment = HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=12, min_samples_leaf=50,
                          max_bins=127, learning_rate=.045, l2_regularization=10., early_stopping=False, random_state=114)
    adjustment.fit(x.loc[recent], meta.loc[recent, "truth"].to_numpy() - refs.loc[recent, "previous_coastal"].to_numpy())
    models = {"grid_cloud_output":{"learner":reg, "columns":list(past.columns), "direct":True},
              "grid_error_correction":{"learner":adjustment, "columns":list(x.columns), "direct":False}}
    ranked = select(vm, predictions(vx, vr, models))
    chosen = ranked[0]
    last_label = int(max(when.max(), meta.loc[recent, "target_start_utc"].max())) + 900
    if last_label > vm.issue_utc.min():
        raise ValueError("Training power reaches the validation forecast origins")
    hashes = {}
    for key in chosen["weights"]:
        if key in models:
            path = folder/(key+".joblib")
            joblib.dump(models[key], path, compress=2)
            hashes[path.name] = file_hash(path)
    table = folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in line.items() if k != "weights"} for line in ranked]).to_csv(table, index=False)
    save_json(folder/"frozen.json", {**chosen, "inputs":src.signed, "models":hashes, "validation_sha256":file_hash(table),
              "training_last_interval_end_utc":last_label, "historical_and_recent_quarters":int(good.sum()),
              "recent_quarters":int(recent.sum()), "selection_rule":"worst validation month, then monthly mean"})
    print(chosen, flush=True)


def run(a):
    src = Upstream(a)
    folder = a.output/"skippd_2019/d1"
    folder.mkdir(parents=True, exist_ok=True)
    if a.phase == "fit":
        fit(folder, src, a.threads)
        return
    cfg = saved(folder)
    if cfg["inputs"] != src.signed:
        raise ValueError("Reference forecasts or original NDFD inputs changed after model selection")
    minutes = 90 if a.phase == "delay" else 30
    meta, x, refs = src.build("test", "export", src.inputs.upstream.history(["train", "val", "test"]), minutes)
    for source, column in ((a.coastal_fit, "previous_coastal"), (a.discussion_fit, "previous_discussion")):
        point_model.paired(source/"test_predictions.csv.gz", meta, refs[column].to_numpy())
    models = {k[:-7]:joblib.load(folder/k) for k in cfg["models"]}
    candidates = predictions(x, refs, models)
    pred = sum(w * candidates[name].to_numpy() for name, w in cfg["weights"].items())
    root = a.output/("delay90" if a.phase == "delay" else "")
    dest = root/"skippd_2019/d1"
    dest.mkdir(parents=True, exist_ok=True)
    save_predictions(dest/"test_predictions.csv.gz", meta, pred, src.inputs.site, "d1")
    first = meta.step <= 96
    save_json(dest/"test.json", {**Scoring(meta[first]).metrics(pred[first]), "selection_sha256":file_hash(folder/"frozen.json")})
    report = audit(root, a.data, "skippd", 1, "d1")
    issued = pd.to_datetime(meta.issue_utc, unit="s", utc=True)
    available = meta.ndfd_available_utc
    if (available.isna().ne(meta.ndfd_wmo_utc.isna()).any() or available.isna().ne(meta.ndfd_reference_utc.isna()).any()
            or (available < meta.ndfd_wmo_utc).any() or (available < meta.ndfd_reference_utc).any()
            or (available + pd.Timedelta(minutes=minutes) > issued).any()
            or (meta.discussion_issued_utc + pd.Timedelta(minutes=30) > issued).any()
            or (meta.coastal_00utc_cycle + pd.Timedelta(hours=4) > issued).any()
            or (meta.coastal_18utc_cycle + pd.Timedelta(hours=4) > issued).any()
            or (meta.bias_history_end_utc > issued).any() or cfg["training_last_interval_end_utc"] > meta.issue_utc.min()):
        raise ValueError("Issued sky grids or an upstream forecast crossed the origin")
    scored = first & meta.truth.notna()
    save_json(dest/"ndfd_audit.json", {"previous_reproduced":True, "discussion_reproduced":True,
              "delay_minutes":minutes, "minimum_age_minutes":float((issued-available).dt.total_seconds().min()/60),
              "maximum_interpolation_hours":3, "scored_quarters":int(scored.sum()),
              "with_native_roof_forecast":int((scored & available.notna()).sum())})
    print(a.phase, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "weather", "regional", "flux", "hourly", "incumbent", "previous", "calibrated", "guidance",
                 "discussions", "discussion-fit", "discussion-registration", "coastal", "native-flux", "coastal-fit",
                 "coastal-registration", "ndfd", "registration", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--phase", choices=("fit", "test", "delay"), required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)

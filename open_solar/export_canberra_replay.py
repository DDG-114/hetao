"""Replay exact frozen Canberra validation points and export causal inputs for online calibration."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import civil_weather_model, gefcom_ir4
from .run import Scoring, combine, file_hash, save_json

PATH_FLAGS = (
    "data", "archive", "airport", "regional", "cfs", "panel", "panel-registration", "jma",
    "prior-jma", "jma-registration", "motion", "raw-images", "previous-sat", "area", "area-registration",
    "echo", "area-source", "two-fit", "two-weather", "two-source", "two-registration", "four-weather",
    "four-source", "registration", "ops-registration", "original", "point-model", "flux-dataset",
    "flux-manifest", "cfs-model", "band-registration", "native-checks", "output", "canberra-taf",
)


def row_trace(meta, features, prediction):
    frame = meta[["zone", "issue_utc", "target_start_utc", "history_end_utc","step","truth"]].copy()
    frame["prediction"] = prediction
    frame["point_clear"] = features.point_clear
    frame["point_elevation"] = features.point_elevation
    frame["target_end_utc"] = frame.target_start_utc + 3600
    return frame


def compare_issued(path, replay):
    cols = ["zone","issue_utc","target_start_utc","step","observed","prediction","scored"]
    observed = pd.read_csv(path,usecols=cols)
    observed = observed.loc[observed.scored].reset_index(drop=True)
    sequence = ["zone","issue_utc","target_start_utc","step"]
    for clock in ("issue_utc","target_start_utc"):
        observed[clock] = pd.to_datetime(observed[clock],utc=True,format="mixed").astype("datetime64[s, UTC]").astype("int64")
    for key in sequence:
        np.testing.assert_array_equal(replay[key].to_numpy(),observed[key].to_numpy())
    np.testing.assert_allclose(replay.truth,observed.observed,rtol=0,atol=5.0001e-9,equal_nan=True)
    np.testing.assert_allclose(replay.prediction,observed.prediction,rtol=0,atol=5.0001e-9)
    return file_hash(path)


def export(args, sites, sources, mode, rel, meter, task, clock, name, frozen, references, taf):
    folder = args.output/clock/rel
    branch = {"test":"history","official":"official","delay":"delay"}[mode]
    dest = args.trace_output/clock/rel
    dest.mkdir(parents=True,exist_ok=True)
    lock = file_hash(args.output/"selection.json")
    fit = folder/"frozen.json"
    before = int(frozen["train_until_utc"])
    if mode == "test":
        meta, features, refs = combine(sources, name, "val", "score")
        valid = meta.issue_utc.ge(before)
        references(features, refs)
        prediction = civil_weather_model.ensemble(folder, frozen, features, refs)
        score = Scoring(meta[valid]).metrics(prediction[valid])
        if any(abs(score[key]-frozen[key])>1e-9 for key in ("mae_accuracy","rmse_accuracy")):
            raise ValueError("Frozen Canberra validation predictions could not be reproduced")
        trace = row_trace(meta,features,prediction)
        trace = trace.loc[trace.issue_utc.ge(before)].reset_index(drop=True)
        checked = dest/"validation.csv.gz"
        trace.to_csv(checked,index=False)
        save_json(dest/"validation.json",{"split":"validation","canberra_selection_sha256":lock,
                  "canberra_frozen_sha256":file_hash(fit),"validation_predictions_sha256":file_hash(checked),
                  "source_meter_sha256":file_hash(meter),"train_until_utc":before,**score})
    meta, features, refs = combine(sources,name,"test","score")
    references(features,refs)
    baseline = civil_weather_model.ensemble(folder,frozen,features,refs)
    history = row_trace(meta,features,baseline)
    expected = {"test":"","official":"official_rolling","delay":"delay_sensitivity"}[mode]
    upstream = args.output/clock/expected/rel/"test_predictions.csv.gz"
    ancestor = compare_issued(upstream,history)
    target = dest/f"{branch}.csv.gz"
    history.to_csv(target,index=False)
    save_json(dest/f"{branch}.json", {"split":branch,"canberra_selection_sha256":lock,
        "canberra_frozen_sha256":file_hash(fit),"original_forecast_sha256":ancestor,"source_meter_sha256":file_hash(meter),
        "trace_predictions_sha256":file_hash(target),"original_time_and_value_match":True,
        "scored_rows":len(history),"measured_rows":int(history.truth.notna().sum())})
    print(clock,name,task,branch,len(history),flush=True)


def run(job):
    # The original renderer is left on disk so the frozen input code digest is verified.
    gefcom_ir4.predict = export
    return gefcom_ir4.task_run(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in PATH_FLAGS:
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--trace-output",required=True,type=Path)
    parser.add_argument("--phase",choices=("test","official","delay"),required=True)
    parser.add_argument("--tasks",nargs="+",type=int,default=list(range(1,16)))
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--jobs",type=int,default=7)
    parser.add_argument("--flux-interval",action="store_true",required=True)
    args = parser.parse_args()
    args.atmosphere_dataset = None
    args.delay_hours, args.interval_delay_hours = 12,30
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, [(args,t) for t in args.tasks]))


if __name__=="__main__":
    main()

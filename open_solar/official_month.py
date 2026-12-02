"""Replay frozen GEFCom task-15 models on the subsequent official June 2014 observations."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .audit import audit
from .data import ECMWF_COLS, Site, _padded, ecmwf_increment, geometry, load_sites
from .features import Inputs, product
from .run import Scoring, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions


@dataclass
class FinalMonthSite(Site):
    june_start: int = 0

    @property
    def cuts(self):
        return int(self.june_start * .6), self.june_start, self.n


def replay_sites(data, solution):
    original = load_sites(data, "gefcom", 15)
    wx_file = data / "gefcom2014_solar/Solar/Task 15/predictors15.csv"
    wx = pd.read_csv(wx_file, usecols=["ZONEID", "TIMESTAMP", *ECMWF_COLS])
    truth = pd.read_csv(solution, usecols=["ZONEID", "TIMESTAMP", "POWER"])
    for frame in (wx, truth):
        frame["start"] = pd.to_datetime(frame.TIMESTAMP, format="%Y%m%d %H:%M", utc=True) - pd.Timedelta(hours=1)
        if frame.duplicated(["ZONEID", "start"]).any():
            raise ValueError("Repeated timestamp within zone")
    result = []
    for s in original:
        new = truth.loc[truth.ZONEID == s.zone].set_index("start").POWER.sort_index()
        june = pd.date_range("2014-06-01", periods=30*24, freq="h", tz="UTC")
        if not new.index.equals(june) or not np.isfinite(new).all() or june[0] != s.time[s.n]:
            raise ValueError("Official observations must follow the original history for all of June")
        idx = _padded(pd.date_range(s.time[0], june[-1], freq="h"))
        n = s.n + len(june)
        power = np.full(len(idx), np.nan)
        power[:s.n], power[s.n:n] = s.power[:s.n], new.to_numpy()
        weather = ecmwf_increment(wx.loc[wx.ZONEID == s.zone].set_index("start").reindex(idx))
        # Recreate the frozen geometry using the exact original training cutoff.
        solar = geometry(idx, s.step, power, s.cuts[0], weather)
        np.testing.assert_array_equal(solar[:s.n], s.solar[:s.n])
        np.testing.assert_equal(weather[:s.n], s.ecmwf[:s.n])
        result.append(FinalMonthSite(s.dataset, s.zone, s.capacity, idx, power, n,
                                     s.step, solar, ecmwf=weather, june_start=s.n))
    return result


def replay(args):
    manifest = json.loads(args.manifest.read_text())
    selected = [r for r in manifest["selection"] if r["dataset"] == "gefcom" and r["task"] == 15]
    if {r["product"] for r in selected} != {"near", "4h", "d1"} or len(selected) != 3:
        raise ValueError("Expected one frozen Task 15 model per horizon")
    solution = args.data / "gefcom2014_solar/Solar/Solution to Task 15/Solution to Task 15.csv"
    sites = replay_sites(args.data, solution)
    inputs = [Inputs(site, sites) for site in sites]
    args.dataset = "gefcom"
    signature = fingerprint(args, 15)
    for row in selected:
        name = row["product"]
        key = args.run / row["relative_freeze"]
        if file_hash(key) != row["candidate_sha256"]:
            raise ValueError(f"Frozen selection changed for {name}")
        frozen = json.loads(key.read_text())
        if frozen["fingerprints"] != signature:
            raise ValueError("Use the original input files and matching training source revision")
        for filename, digest in frozen["model_digests"].items():
            if file_hash(key.parent / filename) != digest:
                raise ValueError(f"Frozen model changed for {name}")
        meta, features, references = combine(inputs, name, "test", "export")
        prediction = np.zeros(len(meta))
        for component, weight in frozen["weights"].items():
            if component in references:
                values = references[component]
            else:
                model = joblib.load(key.parent / (component + ".joblib"))
                values = model_prediction(model, features, references)
            prediction += weight * np.asarray(values)
        dest = args.output / "gefcom_task_15" / name
        dest.mkdir(parents=True, exist_ok=True)
        _, first, stop = product(sites[0], name)
        score_rows = (meta.step > first) & (meta.step <= stop)
        score = Scoring(meta[score_rows]).metrics(prediction[score_rows])
        save_predictions(dest / "test_predictions.csv.gz", meta, prediction, sites[0], name)
        save_json(dest / "test.json", {**score, "manifest_sha256": file_hash(args.manifest),
                  "solution_sha256": file_hash(solution), "candidate_sha256": row["candidate_sha256"],
                  "product": name, "source_month": "2014-06", "training_updates": 0})
        verification = audit(args.output, args.data, "gefcom", 15, name, truth_csv=solution)
        print(name, json.dumps(verification), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "data", "run", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    with threadpool_limits(limits=args.threads):
        replay(args)

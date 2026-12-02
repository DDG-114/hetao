"""Independently compare GEFCom exported predictions and report paired month intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.score_uncertainty import samples
from open_solar.run import save_json


HORIZONS = (("utc", "4h"), ("utc", "d1"), ("local", "d1"))
POLICY = ("Australia/Sydney", "UTC")
LABELS = {"prediction":"validation_frozen", "operational_prediction":"previous_operational",
          "proxy_prediction":"matched_proxy", "point_prediction":"matched_location",
          "point_cfs_prediction":"matched_new_shortwave", "frozen_point_prediction":"previous_frozen_location"}


def collect(root, branch):
    records = []
    for zone, product in HORIZONS:
        for task in range(1,16):
            rel = Path(zone) / branch / f"gefcom_task_{task:02d}" / product
            file = root / rel / "test_predictions.csv.gz"
            audit = json.loads((root / rel / "audit.json").read_text())
            cols = list(LABELS)
            d = pd.read_csv(file, usecols=lambda k: k in {*cols, "zone", "target_start_utc", "scored", "observed"})
            judged = d[d.scored & d.observed.notna()].copy()
            if len(judged) != audit["observed_scoring_points"] or audited_hours(audit) != (4 if product=="4h" else 72):
                raise ValueError("Audit and scored rows disagree")
            times = pd.to_datetime(judged.target_start_utc, format="mixed", utc=True)
            zone_name = POLICY[0] if zone == "local" else POLICY[1]
            judged["month"] = times.dt.tz_convert(zone_name).dt.strftime("%Y-%m")
            measurements = ["zone", "month"]
            error = judged[[k for k in cols if k in judged]].sub(judged.observed, axis=0)
            groups = [judged[key] for key in measurements]
            rmse = 100*(1-np.sqrt(error.pow(2).groupby(groups).mean()))
            mae = 100*(1-error.abs().groupby(groups).mean())
            if abs(rmse.prediction.groupby("zone").mean().mean() - audit["rmse_accuracy"])>1e-5:
                raise ValueError("Independently reported test score differs from the original audit")
            table = pd.concat((rmse.rename(columns=lambda k:LABELS[k]+"_rmse_accuracy"),
                               mae.rename(columns=lambda k:LABELS[k]+"_mae_accuracy"),
                               judged.groupby(measurements)["observed"].size().rename("points")), axis=1)
            table = table.reset_index()
            cfg = json.loads((root / zone / f"gefcom_task_{task:02d}" / product / "frozen.json").read_text())
            records.append(table.assign(task=task, product=product, clock=zone, candidate=cfg["candidate"]))
    return pd.concat(records, ignore_index=True)


def audited_hours(audit):
    return audit["output_steps_per_issue"]


def summary(table):
    results = []
    rng = np.random.default_rng(114)
    for (zone, product), group in table.groupby(["clock", "product"], sort=False):
        cols = [k for k in group if k.endswith("_rmse_accuracy")]
        monthly = group.groupby(["task", "zone"])[cols].mean().groupby("task").mean()
        values = monthly.to_numpy()
        m = {key.removesuffix("_rmse_accuracy"):float(val) for key,val in monthly.mean().items()}
        intervals = {}
        draws = values[samples(len(monthly),3,10000,rng)].mean(axis=1)
        for key, before in (("validation_frozen", "previous_operational"), ("matched_location", "matched_proxy"),
                            ("matched_new_shortwave", "matched_location"), ("validation_frozen", "previous_frozen_location")):
            a, b = key+"_rmse_accuracy", before+"_rmse_accuracy"
            if a not in cols or b not in cols:
                continue
            delta = m[key] - m[before]
            bounds = np.quantile(draws[:,cols.index(a)]-draws[:,cols.index(b)],[.025,.975])
            intervals[key+" minus "+before] = {"delta_pp":delta,"95pct":[float(i) for i in bounds],
                                               "months_improved":int(monthly[a].gt(monthly[b]).sum())}
        results.append({"clock":zone,"product":product,"station_month_rows":len(group),"tasks":len(monthly),
                        "scored_points":int(group.points.sum()),
                        "station_months_at_95":int(group.validation_frozen_rmse_accuracy.ge(95).sum()),
                        "tasks_at_95":int(monthly.validation_frozen_rmse_accuracy.ge(95).sum()),
                        "average_rmse_accuracy":m,"comparisons":intervals})
    return results


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--branch", default="official_rolling")
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--json", type=Path, required=True)
    a=p.parse_args()
    table = collect(a.root,a.branch)
    table.to_csv(a.csv,index=False,float_format="%.8f")
    save_json(a.json,summary(table))

"""Backtest geographically resolved NDFD precipitation risk for Stanford."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import day_analogue as day, front_risk, ndfd_rain_inputs as rain
from .gefs_revision import RevisionWeather
from .run import file_hash, save_json

# The incremental candidates share the same architecture and pre-issue inputs.
ADDED_COLUMNS = 2 * len(rain.SITES)


class RainRevision(RevisionWeather):
    def __init__(self, current, previous, precip):
        super().__init__(current, previous)
        self.rain = precip

    def lookup(self, issue, midpoint, buffer_minutes):
        controls, arrived = super().lookup(issue, midpoint, buffer_minutes)
        reader = self.rain[45 + buffer_minutes]
        (probability, amount), _ = reader.lookup(issue, midpoint)
        return np.column_stack([controls, probability / 100., np.log1p(amount)]), arrived


def fit_matched_control(augmented, historical):
    return {"matched_augmented": front_risk.train(augmented[:, :, :-ADDED_COLUMNS], historical["labels"])}


def predictions(models, x, reference, baseline):
    standard = {**models, "augmented": models["matched_augmented"]}
    original, _, _ = front_risk.candidates(standard, x[:, :, :-ADDED_COLUMNS], reference, baseline)
    enhanced, p50, p72 = front_risk.candidates(models, x, reference, baseline)
    current = original.risk_change_full.to_numpy().reshape(baseline.shape)
    updated = enhanced.risk_change_full.to_numpy().reshape(baseline.shape)
    hourly_available = np.isfinite(x[:, :, -ADDED_COLUMNS:]).any(axis=2)
    supported = np.stack([np.interp(row, day.CENTERS, available.astype(float)) > .01
                          for row, available in zip(reference["hour"], hourly_available)])
    choices = {"coastal_baseline": current.ravel(),
               "issued_precipitation_risk": np.where(supported, updated, current).ravel()}
    return pd.DataFrame(choices), p50, p72


def audit_precip(output, archive, phase):
    folder = output / ("delay6" if phase == "delay" else "") / "skippd_2019/d1"
    rows = pd.read_csv(folder / "test_predictions.csv.gz",
                       usecols=["issue_utc", "target_start_utc", "step", "observed", "scored"])
    first = rows.loc[rows.step.le(96)].copy()
    if (not first.scored.all() or len(first) == 0 or first.duplicated(["issue_utc", "target_start_utc"]).any()
            or not rows.groupby("issue_utc").size().eq(288).all()):
        raise ValueError("Rain audit encountered a changed Stanford forecast window")
    issue = pd.to_datetime(first.issue_utc, utc=True, format="mixed").astype("datetime64[s, UTC]").astype("int64").to_numpy()
    middle = pd.to_datetime(first.target_start_utc, utc=True, format="mixed").astype("datetime64[s, UTC]").astype("int64").to_numpy()+450
    _, clocks = archive.lookup(issue, middle)
    available = clocks >= 0
    lead = np.where(available, (issue[:, None] - clocks)/60., np.inf)
    if np.any(lead < archive.minutes):
        raise ValueError("A rain bulletin was admitted after the permitted cutoff")
    observed = first.observed.notna().to_numpy()
    save_json(folder / "ndfd_rain_audit.json", {
        "source_sha256": archive.sha256, "cutoff_minutes": archive.minutes,
        "planned_scoring_points": int(len(first)), "observed_scoring_points": int(observed.sum()),
        "observed_with_pop": int(available[observed, 0].sum()),
        "observed_with_qpf": int(available[observed, 1].sum()),
        "min_rain_receipt_margin_minutes": float(np.min(lead)) if available.any() else None,
        "independently_checked_native_intervals": True,
    })


if __name__ == "__main__":
    parser = front_risk.parser(__doc__)
    parser.add_argument("--prior-gefs", required=True, type=Path)
    parser.add_argument("--prior-source", required=True, type=Path)
    parser.add_argument("--rain", required=True, type=Path)
    parser.add_argument("--incumbent-risk-fit", required=True, type=Path)
    args = front_risk.arguments(parser)
    predecessor = args.incumbent_risk_fit / "frozen.json"
    original = json.loads(predecessor.read_text())
    if args.frontal or not args.gefs or not args.calibrate_risk_effect or original["weights"] != {"risk_change_full": 1.0}:
        parser.error("Use the four-member west-coast revision baseline")
    if json.loads(args.prior_source.read_text())["sha256"] != file_hash(args.prior_gefs):
        parser.error("Earlier GEFS archive differs from its source receipt")
    readers = {minutes: rain.RainArchive(args.rain, minutes) for minutes in rain.CUTS}
    with threadpool_limits(limits=args.threads):
        front_risk.run(
            args,
            ensemble_loader=partial(RainRevision, previous=args.prior_gefs, precip=readers),
            extra_signatures={
                "gefs_prior_cycle": file_hash(args.prior_gefs), "gefs_prior_source": file_hash(args.prior_source),
                "incumbent_risk_selection": file_hash(predecessor), "rain_manifest": file_hash(args.rain/"source.json"),
                "rain_main": readers[45].sha256, "rain_delay": readers[105].sha256,
                "rain_reader": file_hash(Path(rain.__file__)), "rain_estimator": file_hash(Path(__file__)),
            },
            extend_training=fit_matched_control, forecasts=predictions,
        )
    if args.phase != "fit":
        audit_precip(args.output, readers[105 if args.phase == "delay" else 45], args.phase)

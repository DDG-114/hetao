"""Test end-labelled CFS flux windows while preserving original model cycles."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .features import windows

WINDOW_SECONDS = 6 * 3600
CYCLE_FIELDS = ("interval_current_cycle_utc", "interval_prior_cycle_utc", "interval_centered_cycle_utc")


class IntervalInputs:
    def __init__(self, shortwave, delay):
        self.shortwave = shortwave
        self.base = shortwave.base
        self.delay = delay

    def build(self, name, split, mode):
        meta, x, refs = self.shortwave.build(name, split, mode)
        issue, target, _ = windows(self.base.s, name, split, mode)
        origin, midpoint = self.base.unix[issue], self.base.unix[target] + 1800
        ending = (midpoint // WINDOW_SECONDS + 1) * WINDOW_SECONDS
        archive, cells = self.shortwave.archive, self.shortwave.cells
        delay = self.delay
        window, ratio, current = archive.lookup(origin, ending, cells, delay)
        _, earlier, previous = archive.lookup(origin - WINDOW_SECONDS, ending, cells, delay)
        _, shifted, centered = archive.lookup(origin, midpoint + WINDOW_SECONDS // 2, cells, delay)
        weights = self.shortwave.weights
        transmission = ratio[:, :4] @ weights
        measure = {
            "band_window_mean_shortwave": window[:, :4, 0] @ weights,
            "band_window_mean_clear_sky": window[:, :4, 1] @ weights,
            "band_window_transmission": transmission,
            "band_window_transmission_revision": transmission - earlier[:, :4] @ weights,
            "band_centered_transmission": shifted[:, :4] @ weights,
            "band_disaggregated_power": self.shortwave.parent.clear[target] * transmission,
        }
        for key, clocks in zip(CYCLE_FIELDS, (current, previous, centered)):
            meta[key] = pd.to_datetime(clocks, unit="s", utc=True).where(clocks >= 0)
        meta["interval_target_end_utc"] = pd.to_datetime(ending, unit="s", utc=True)
        return meta, pd.concat([x, pd.DataFrame(measure, index=x.index, dtype=np.float32)], axis=1), refs


def check_native_flux(proof_path, archive):
    proof = json.loads(proof_path.read_text())
    rows = proof["files"]
    if proof["compact_sha256"] != archive.digest or len(rows) < 12:
        raise ValueError("Independent native shortwave samples do not match the interval input")
    for row in rows:
        fields = row["fields"]
        if set(fields) != {"sdswrf", "csdsf"} or any(
            item["stepType"] != "instant" or item["startStep"] != row["lead_hours"]
            or item["endStep"] != row["lead_hours"] or item["maximum_cache_delta_wm2"] > .00013
            for item in fields.values()
        ):
            raise ValueError("An original forecast field has unexpected metadata or values")


def verify_intervals(frame, origin, delay):
    judged = frame.scored & frame.observed.notna()
    count = {}
    for key, extra in zip(CYCLE_FIELDS, (0, 6, 0)):
        clock = pd.to_datetime(frame[key], utc=True, format="mixed")
        eligible = clock.notna()
        if (clock + pd.Timedelta(hours=delay + extra) > origin).any():
            raise ValueError("An interval feature used a cycle after the issue cutoff")
        count[key] = int((eligible & judged).sum())
    midpoint = pd.to_datetime(frame.target_start_utc, utc=True, format="mixed") + pd.Timedelta(minutes=30)
    ending = pd.to_datetime(frame.interval_target_end_utc, utc=True, format="mixed")
    if not (ending == midpoint.dt.floor("6h") + pd.Timedelta(hours=6)).all():
        raise ValueError("An interval feature used the wrong native target window")
    return {"interval_scored": count[CYCLE_FIELDS[0]], "interval_receipt_delay_hours": delay,
            "same_cycle_native_window_verified": True, **count}

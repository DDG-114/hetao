"""Causal thermal and water-vapour features for the GEFCom solar forecasts."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from .features import windows
from .gefcom_interval_inputs import WINDOW_SECONDS
from .run import file_hash

NAMES = ("downward_longwave", "clear_downward_longwave", "precipitable_water")
CLOCK_FIELDS = ("atmosphere_current_cycle_utc", "atmosphere_prior_cycle_utc")


class AtmosphereArchive:
    def __init__(self, path, source, shortwave):
        self.digest = file_hash(path)
        manifest = json.loads(source.read_text())
        if manifest["sha256"] != self.digest or manifest["shortwave_reference_sha256"] != shortwave.digest:
            raise ValueError("Native thermal archive or its shortwave grid signature has changed")
        with np.load(path, allow_pickle=False) as data:
            self.cycles, self.weather = data["cycle"], data["weather"]
            expected = (len(shortwave.cycles), 15, len(shortwave.lat), len(NAMES))
            if (self.weather.shape != expected or tuple(data["names"]) != NAMES
                    or not np.array_equal(data["leads"], np.arange(6, 91, 6))
                    or not np.array_equal(self.cycles, shortwave.cycles)
                    or not np.array_equal(data["lat"], shortwave.lat)
                    or not np.array_equal(data["lon"], shortwave.lon)):
                raise ValueError("Thermal and shortwave archive coordinates or time axis differ")

    def lookup(self, origin, target, cells, delay):
        latest = np.searchsorted(self.cycles, origin - delay * 3600, side="right") - 1
        cycles = np.full(len(origin), -1, dtype=np.int64)
        features = np.full((len(origin), len(cells), 3), np.nan, dtype=np.float32)
        target_end = (target // WINDOW_SECONDS + 1) * WINDOW_SECONDS
        for age in range(15):
            row = latest - age
            needed = np.flatnonzero((row >= 0) & (cycles < 0))
            if len(needed) == 0:
                break
            row = row[needed]
            stamps = self.cycles[row]
            ending = (target_end[needed] - stamps) // WINDOW_SECONDS - 1
            relative = (target[needed] - stamps) / WINDOW_SECONDS - 1.
            before, after = np.floor(relative).astype(int), np.ceil(relative).astype(int)
            allowed = (ending >= 0) & (ending < 15) & (before >= 0) & (after < 15)
            row = row[allowed]
            thermal = self.weather[row[:, None], ending[allowed, None], cells, :2]
            humidity_before = self.weather[row[:, None], before[allowed, None], cells, 2]
            humidity_after = self.weather[row[:, None], after[allowed, None], cells, 2]
            weight = (relative[allowed] - before[allowed])[:, None]
            water = (1. - weight) * humidity_before + weight * humidity_after
            assembled = np.concatenate((thermal, water[..., None]), axis=2)
            usable = np.isfinite(assembled).all(axis=(1, 2))
            selected = needed[allowed][usable]
            features[selected] = assembled[usable]
            cycles[selected] = self.cycles[row[usable]]
        if np.any((cycles >= 0) & (cycles + delay * 3600 > origin)):
            raise ValueError("A native thermal model cycle missed the issue cutoff")
        return features, cycles


class AtmosphereInputs:
    def __init__(self, interval, atmosphere, delay):
        self.interval, self.atmosphere, self.delay, self.base = interval, atmosphere, delay, interval.base

    def build(self, name, split, mode):
        meta, x, refs = self.interval.build(name, split, mode)
        issue, target, _ = windows(self.base.s, name, split, mode)
        origin, midpoint = self.base.unix[issue], self.base.unix[target] + 1800
        shortwave = self.interval.shortwave
        recent, now = self.atmosphere.lookup(origin, midpoint, shortwave.cells, self.delay)
        prior, then = self.atmosphere.lookup(origin - WINDOW_SECONDS, midpoint, shortwave.cells, self.delay)
        excess = recent[:, :, 0] - recent[:, :, 1]
        excess_then = prior[:, :, 0] - prior[:, :, 1]
        weights = shortwave.weights
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values = {
                "atmosphere_cloud_lw_enhancement": excess[:, :4] @ weights,
                "atmosphere_cloud_lw_spread": np.nanstd(excess, axis=1),
                "atmosphere_cloud_lw_revision": (excess - excess_then)[:, :4] @ weights,
                "atmosphere_clear_longwave": recent[:, :4, 1] @ weights,
                "atmosphere_precipitable_water": recent[:, :4, 2] @ weights,
                "atmosphere_water_revision": (recent[:, :4, 2] - prior[:, :4, 2]) @ weights,
            }
        for key, stamp in zip(CLOCK_FIELDS, (now, then)):
            meta[key] = pd.to_datetime(stamp, unit="s", utc=True).where(stamp >= 0)
        return meta, pd.concat([x, pd.DataFrame(values, index=x.index, dtype=np.float32)], axis=1), refs


def verify_atmosphere(frame, issue, delay):
    counts = {}
    observed = frame.scored & frame.observed.notna()
    for key, older in zip(CLOCK_FIELDS, (0, 6)):
        cycle = pd.to_datetime(frame[key], utc=True, format="mixed")
        if (cycle + pd.Timedelta(hours=delay + older) > issue).any():
            raise ValueError("A thermal weather forecast was not yet eligible")
        counts[key] = int((cycle.notna() & observed).sum())
    return {"atmosphere_scored": counts[CLOCK_FIELDS[0]], "atmosphere_receipt_delay_hours": delay, **counts}

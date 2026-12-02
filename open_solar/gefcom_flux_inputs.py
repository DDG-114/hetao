"""Use dated, six-hourly NOAA CFSv2 fluxes on the exact GEFCom station locations."""
from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from open_solar.features import finite_or, windows
from open_solar.run import file_hash

FIELDS = ("shortwave", "clear_shortwave")
LEADS = np.arange(6, 91, 6)


class ShortwaveArchive:
    def __init__(self, file, manifest):
        self.digest = file_hash(file)
        self.manifest_digest = file_hash(manifest)
        signed = json.loads(manifest.read_text())
        if signed["sha256"] != self.digest:
            raise ValueError("Shortwave archive hash differs from the original source inventory")
        with np.load(file) as data:
            self.cycles = data["cycle"]
            self.values = data["weather"]
            self.lat, self.lon = data["lat"],data["lon"]
            if tuple(data["names"]) != FIELDS or not np.array_equal(data["leads"], LEADS):
                raise ValueError("Unexpected CFS shortwave variables or lead hours")
        if not np.all(np.diff(self.cycles) == 21600) or self.values.shape != (
                len(self.cycles), len(LEADS), len(self.lat), len(FIELDS)):
            raise ValueError("CFS shortwave forecast grid or calendar differs")
        self.missing = int(np.isnan(self.values).all(axis=(1,2)).sum())
        if self.missing != len(signed["missing"]):
            raise ValueError("Missing source cycles differ from the inventory")

    def lookup(self, origin, midpoint, cells, delay):
        # Take a newer cycle only if it contains the two same-vintage field endpoints.
        cycle = np.full(len(origin), -1, dtype=np.int64)
        out = np.full((len(origin), len(cells), len(FIELDS)), np.nan, dtype=np.float32)
        ratio = np.full((len(origin), len(cells)), np.nan, dtype=np.float32)
        latest = np.searchsorted(self.cycles, origin - delay*3600, side="right") - 1
        for age in range(15):
            row = latest - age
            possible = (row >= 0) & (cycle < 0)
            idx = np.flatnonzero(possible)
            if not len(idx):
                break
            row = row[idx]
            fraction = ((midpoint[idx]-self.cycles[row])/3600. - 6.)/6.
            lower, upper = np.floor(fraction).astype(int), np.ceil(fraction).astype(int)
            within = (lower >= 0) & (upper < len(LEADS))
            idx, row, a, b = idx[within], row[within], lower[within], upper[within]
            left = self.values[row[:, None], a[:, None], cells]
            right = self.values[row[:, None], b[:, None], cells]
            valid = np.isfinite(left).all(axis=(1,2)) & np.isfinite(right).all(axis=(1,2))
            selected = idx[valid]
            fraction = (fraction[within][valid] - a[valid]).astype(np.float32)[:, None]
            left, right = left[valid], right[valid]
            out[selected] = (1.-fraction[:,:,None])*left + fraction[:,:,None]*right
            # Interpolate transmission rather than raw shortwave across sunrise.
            previous = np.where(left[...,1]>30, left[...,0]/np.maximum(left[...,1],30.), np.nan)
            following = np.where(right[...,1]>30, right[...,0]/np.maximum(right[...,1],30.), np.nan)
            ratio[selected] = np.where(np.isfinite(previous)&np.isfinite(following),
                (1.-fraction)*previous + fraction*following, finite_or(previous, following)).clip(0,1.25)
            cycle[selected] = self.cycles[row[valid]]
        if np.any((cycle >= 0) & (cycle+delay*3600 > origin)):
            raise ValueError("CFS vintage is too recent for this model issue")
        return out, ratio, cycle


class FluxInputs:
    def __init__(self, parent, archive, coordinates, delay):
        self.parent, self.archive, self.delay, self.base = parent, archive, delay, parent.base
        lat, lon = coordinates[self.base.s.zone]
        distance = (archive.lat-lat)**2 + ((archive.lon-lon)*np.cos(np.deg2rad(lat)))**2
        self.cells = np.argsort(distance, kind="stable")[:9]
        self.weights = 1/np.maximum(distance[self.cells[:4]], 1e-10)
        self.weights /= self.weights.sum()

    def build(self, name, split, mode):
        meta, x, refs = self.parent.build(name, split, mode)
        issue, target, _ = windows(self.base.s, name, split, mode)
        origin, midpoint = self.base.unix[issue], self.base.unix[target]+1800
        fields, ratio, cycle = self.archive.lookup(origin, midpoint, self.cells, self.delay)
        _, earlier, old_cycle = self.archive.lookup(origin-21600, midpoint, self.cells, self.delay)
        centre = ratio[:, :4] @ self.weights
        old = earlier[:, :4] @ self.weights
        physical = np.clip(finite_or(self.parent.clear[target]*centre, refs.operational_physics), -.02, 1.1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            columns = {"flux_point":fields[:, :4, 0] @ self.weights,
                       "flux_clear":fields[:, :4, 1] @ self.weights,
                       "flux_ratio":centre, "flux_spread":np.nanstd(ratio, axis=1),
                       "flux_revision":centre-old, "flux_physics":physical,
                       "flux_cycle_age":np.where(cycle>=0, (origin-cycle)/3600, np.nan)}
        refs["cfs_shortwave"] = physical
        for key, values in (("shortwave_current_cycle_utc", cycle), ("shortwave_prior_cycle_utc", old_cycle)):
            meta[key] = pd.to_datetime(values, unit="s", utc=True).where(values>=0)
        return meta, pd.concat([x,pd.DataFrame(columns,index=x.index,dtype=np.float32)],axis=1), refs


def verify_flux(frame, origin, delay):
    totals = {}
    for field, lag in (("shortwave_current_cycle_utc",0), ("shortwave_prior_cycle_utc",6)):
        dt = pd.to_datetime(frame[field], format="mixed", utc=True)
        if (dt+pd.Timedelta(hours=delay+lag) > origin).any():
            raise ValueError("CFS shortwave cycle misses the simulated delivery time")
        totals[field] = int((dt.notna() & frame.scored & frame.observed.notna()).sum())
    return totals

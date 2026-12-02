"""Look up original NDFD sky forecasts with both WMO issue and GRIB reference times before cutoff."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .coastal_weather import SITES
from .run import file_hash


class GridSky:
    def __init__(self, folder):
        filename = folder / "stanford_ndfd.npz"
        source = json.loads((folder / "source.json").read_text())
        if file_hash(filename) != source["archive_sha256"] or file_hash(folder / "inventory.json") != source["inventory_sha256"]:
            raise ValueError("NDFD inputs disagree with their source inventory")
        with np.load(filename) as z:
            if tuple(z["sites"]) != tuple(SITES):
                raise ValueError("NDFD site order does not match the registered locations")
            issued, ref, ready, valid, cover = (z[k] for k in ("issued", "reference", "available", "valid", "cloud"))
        self.index(issued, ref, ready, valid, cover)

    def index(self, issued, ref, ready, valid, cover):
        if np.any(ready < np.maximum(issued, ref)) or np.any(valid < ref):
            raise ValueError("Inconsistent native bulletin or model reference time")
        order = np.lexsort((valid, ref, issued))
        issued, ref, ready, valid, cover = (items[order] for items in (issued, ref, ready, valid, cover))
        starts = np.r_[0, np.flatnonzero((np.diff(issued) != 0) | (np.diff(ref) != 0)) + 1]
        self.issued = issued[starts]
        self.reference = ref[starts]
        self.tables = []
        for begin, end in zip(starts, np.r_[starts[1:], len(issued)]):
            if np.any(np.diff(valid[begin:end]) <= 0):
                raise ValueError("Conflicting target in an issued NDFD grid")
            self.tables.append((valid[begin:end], ready[begin:end], cover[begin:end]))

    def lookup(self, issue, target, buffer_minutes):
        issue, target = np.asarray(issue), np.asarray(target)
        result = np.full((len(issue), len(SITES)), np.nan, dtype=np.float32)
        times = np.full((len(issue), 3), -1, dtype=np.int64)
        for ts in np.unique(issue):
            positions = np.flatnonzero(issue == ts)
            cutoff = ts - buffer_minutes * 60
            latest = np.searchsorted(self.issued, cutoff, side="right") - 1
            for run in range(latest, -1, -1):
                if self.issued[run] < cutoff - 72 * 3600 or not len(positions):
                    break
                if self.reference[run] > cutoff:
                    continue
                clock, ready, values = self.tables[run]
                target_times = target[positions]
                right = np.searchsorted(clock, target_times).clip(0, len(clock) - 1)
                left = np.where(clock[right] == target_times, right, np.maximum(0, right - 1))
                gap = clock[right] - clock[left]
                arrival = np.maximum(ready[left], ready[right])
                ok = ((clock[left] <= target_times) & (target_times <= clock[right]) & (gap <= 10800)
                      & (arrival <= cutoff) & np.isfinite(values[left, 0]) & np.isfinite(values[right, 0]))
                dest = positions[ok]
                f = ((target_times[ok] - clock[left[ok]]) / np.maximum(1, gap[ok]))[:, None]
                result[dest] = values[left[ok]] + f * (values[right[ok]] - values[left[ok]])
                times[dest, 0], times[dest, 1], times[dest, 2] = self.issued[run], self.reference[run], arrival[ok]
                positions = positions[~ok]
        return result, times


def fields(archive, issue, start, geometry, delay):
    now = np.asarray(start) + 450
    cover, timing = archive.lookup(issue, now, delay)
    x = {f"ndfd_{site}":cover[:, i] for i, site in enumerate(SITES)}
    roof, coast, foothill, moffett = cover[:, :4].T
    x["roof_minus_coast"] = roof - coast
    x["roof_minus_foothill"] = roof - foothill
    x["roof_minus_moffett"] = roof - moffett
    blend = np.where(np.isfinite(foothill) & np.isfinite(moffett), .7 * roof + .15 * foothill + .15 * moffett, roof)
    x["ndfd_transmission"] = 1. - .78 * np.clip(blend, 0, 1) ** 2.15
    for k in ("roof_amplitude", "solar_up", "solar_east", "solar_north"):
        x[k] = geometry[k].to_numpy()
    x["ndfd_physics"] = np.clip(x["roof_amplitude"] * x["ndfd_transmission"], -.02, 1.1)
    x["ndfd_lead_hours"] = np.where(timing[:,1] >= 0, (now - timing[:,1]) / 3600., np.nan)
    return pd.DataFrame(x, index=geometry.index, dtype=np.float32), timing

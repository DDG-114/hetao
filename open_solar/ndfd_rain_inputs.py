"""Look up published NDFD precipitation over the original accumulation intervals."""
from __future__ import annotations

import json

import numpy as np

from .coastal_weather import SITES
from .run import file_hash

HOUR = 3600
CUTS = (45, 105)
GRIDS = ("pacific_sw_5km", "conus_2p5km")
ARCHIVES = {45: "stanford_ndfd_precip.npz", 105: "stanford_ndfd_precip_delay105.npz"}
PREFIXES = (("pop", "pop_pct", 12), ("qpf", "qpf_mm", 6))


class RainArchive:
    def __init__(self, folder, minutes):
        self.minutes = minutes
        manifest = json.loads((folder / "source.json").read_text())
        path = folder / ARCHIVES[minutes]
        self.sha256 = file_hash(path)
        if manifest["outputs"][path.name]["sha256"] != self.sha256:
            raise ValueError("The NDFD precipitation archive differs from its source record")
        with np.load(path, allow_pickle=False) as data:
            self.cycles, self.issues = data["cycle"], data["issue_utc"]
            if int(data["publication_safety_minutes"]) != minutes:
                raise ValueError("NDFD artifact uses a different issue buffer")
            if (tuple(data["sites"]) != tuple(SITES) or tuple(data["grids"]) != GRIDS
                    or self.cycles.shape != self.issues.shape or len(self.cycles) == 0
                    or np.any(np.diff(self.issues) <= 0) or np.any(np.diff(self.cycles) <= 0)
                    or np.any(self.cycles % 86400) or np.any((self.issues - self.cycles < 6 * HOUR)
                                                          | (self.issues - self.cycles >= 8 * HOUR))):
                raise ValueError("Unexpected NDFD date, issue or spatial layout")
            self.fields = []
            for key, field, hours in PREFIXES:
                end = data[f"{key}_end_lead_h"].astype(np.int64)
                start = data[f"{key}_start_lead_h"].astype(np.int64)
                source = [data[f"{key}_{clock}_utc"] for clock in ("available", "wmo", "reference", "object")]
                values = data[field]
                digests = data[f"{key}_message_sha256"]
                native_start = data[f"{key}_interval_start_utc"]
                native_end = data[f"{key}_interval_end_utc"]
                duration = data[f"{key}_native_interval_h"]
                rows = (len(self.cycles), len(GRIDS), len(end))
                if (not np.array_equal(end, np.arange(hours, 36 + 1, hours))
                        or not np.array_equal(start, end - hours)
                        or values.shape != (*rows, len(SITES)) or digests.shape != rows
                        or any(a.shape != rows for a in [*source, native_start, native_end, duration])):
                    raise ValueError(f"Unexpected NDFD {key} interval matrix")
                ready, wmo, reference, outer = source
                found = ready >= 0
                start_epoch = self.cycles[:, None, None] + start[None, None, :] * HOUR
                stop_epoch = self.cycles[:, None, None] + end[None, None, :] * HOUR
                if (np.any(ready != np.maximum.reduce([wmo, reference, outer]))
                        or np.any((ready + minutes * 60 > self.issues[:, None, None]) & found)
                        or np.any(found & ((native_start != start_epoch) | (native_end != stop_epoch) | (duration != hours)))
                        or np.any((reference >= stop_epoch) & found)
                        or np.any(found != (digests != ""))
                        or np.any(found != np.isfinite(values).any(axis=3))
                        or np.any((values < 0) | (values > (100 if key == "pop" else 500)))):
                    raise ValueError(f"Inconsistent source availability or values in NDFD {key}")
                self.fields.append((start * HOUR, end * HOUR, values, ready))

    def lookup(self, origin, midpoint):
        indices = np.searchsorted(self.issues, origin).clip(0, len(self.issues) - 1)
        active = origin == self.issues[indices]
        offset = midpoint - self.cycles[indices]
        matrix, clocks = [], []
        for starts, ends, values, available in self.fields:
            # Half-open UTC intervals are retained for both PoP and accumulations.
            steps = np.searchsorted(ends, offset, side="right").clip(0, len(ends) - 1)
            target = active & (offset >= starts[steps]) & (offset < ends[steps])
            chosen = values[indices, :, steps]
            candidates = available[indices, :, steps]
            timely = target[:, None] & (candidates >= 0) & (candidates + self.minutes * 60 <= origin[:, None])
            visible = timely[:, :, None] & np.isfinite(chosen)
            # Use the 2.54 km grid when present at the exact site and lead.
            result = np.where(visible[:, 1], chosen[:, 1], np.where(visible[:, 0], chosen[:, 0], np.nan))
            dates = np.where(visible[:, 1], candidates[:, 1, None],
                             np.where(visible[:, 0], candidates[:, 0, None], -1))
            matrix.append(result)
            clocks.append(dates.max(axis=1))
        return matrix, np.column_stack(clocks)

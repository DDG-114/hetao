"""Keep native accumulated precipitation aligned to the half-open validity window."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from open_solar import ndfd_rain_inputs as rain
from open_solar.run import file_hash


class NativeRainIntervalTest(unittest.TestCase):
    def test_exact_boundary_uses_next_slot_and_preserves_grid_fallback(self):
        cycle = 1565827200
        issue = cycle + 24300
        received = issue - 3600
        with TemporaryDirectory() as work:
            folder = Path(work)
            filename = folder / rain.ARCHIVES[45]
            data = {
                "cycle": [cycle], "issue_utc": [issue], "sites": list(rain.SITES), "grids": rain.GRIDS,
                "publication_safety_minutes": 45,
            }
            for prefix, field, duration in rain.PREFIXES:
                ends = np.arange(duration, 37, duration, dtype=np.int16)
                shape = (1, 2, len(ends))
                magnitude = np.arange(len(ends))[None, None, :, None] * 10 + np.array([3, 5])[None, :, None, None]
                values = np.broadcast_to(magnitude, (*shape, len(rain.SITES))).astype(float).copy()
                values[:, 1, :, 2] = np.nan
                for label, value in {"wmo_utc": received-60, "reference_utc": received,
                                     "object_utc": received-60, "available_utc": received,
                                     "native_interval_h": duration, "message_sha256": "a" * 64}.items():
                    data[f"{prefix}_{label}"] = np.full(shape, value)
                data[f"{prefix}_start_lead_h"] = ends - duration
                data[f"{prefix}_end_lead_h"] = ends
                data[f"{prefix}_interval_start_utc"] = np.broadcast_to(cycle + (ends.astype(int)-duration)*3600, shape)
                data[f"{prefix}_interval_end_utc"] = np.broadcast_to(cycle + ends.astype(int)*3600, shape)
                data[field] = values
            np.savez_compressed(filename, **data)
            receipt = {"outputs": {filename.name: {"sha256": file_hash(filename)}}}
            (folder / "source.json").write_text(json.dumps(receipt))
            reader = rain.RainArchive(folder, 45)
            issues = np.array([issue, issue, issue-15, issue])
            targets = cycle + np.array([43200-1, 43200, 43200, 36*3600])
            (pop, qpf), clocks = reader.lookup(issues, targets)
            np.testing.assert_array_equal(pop[:2, 0], [5., 15.])
            np.testing.assert_array_equal(qpf[:2, 0], [15., 25.])
            self.assertEqual(qpf[1, 2], 23.)
            self.assertTrue(np.all(clocks[:2] == received))
            self.assertTrue(np.all(clocks[2:] == -1))
            self.assertTrue(np.isnan(pop[2:]).all() and np.isnan(qpf[2:]).all())

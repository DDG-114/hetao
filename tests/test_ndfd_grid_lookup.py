import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from open_solar.coastal_weather import SITES
from open_solar import ndfd
from open_solar.ndfd_inputs import GridSky


class GridSkyTests(unittest.TestCase):
    def test_cache_from_older_reader_is_rebuilt_before_reuse(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "days").mkdir()
            cached = folder / "days/20180901.json"
            cached.write_text('{"date":"2018-09-01", "fields":[{"old_grid":true}]}')
            job = (folder, date(2018, 9, 1), False)
            with patch.object(ndfd, "fetch", return_value=None) as fetch:
                self.assertEqual(ndfd.daily(job), cached)
                fetch.assert_called_once()
            receipt = json.loads(cached.read_text())
            self.assertEqual(receipt["fields"], [])
            self.assertEqual(receipt["extractor_sha256"], ndfd.EXTRACTOR_SHA256)
            with patch.object(ndfd, "fetch") as fetch:
                self.assertEqual(ndfd.daily(job), cached)
                fetch.assert_not_called()

    def test_native_packed_index_on_alternating_rows(self):
        self.assertEqual(ndfd.packed_point_index(54342, 312, True), 54342)  # Stanford roof, row 174
        self.assertEqual(ndfd.packed_point_index(53410, 312, True), 171 * 312 + 253)  # San Jose, row 171
        self.assertEqual(ndfd.packed_point_index(53410, 312, False), 53410)
        self.assertEqual([ndfd.packed_point_index(i, 3, True) for i in range(9)],
                         [0, 1, 2, 5, 4, 3, 6, 7, 8])

    def test_empty_original_requires_confirmation_from_byte_range(self):
        empty = Mock(status_code=200, content=b"")
        confirmed = Mock(status_code=206, headers={"Content-Range":"bytes 0--1/0"})
        with TemporaryDirectory() as tmp, patch.object(ndfd.HTTP, "get", side_effect=[empty,confirmed]) as get:
            path = Path(tmp)/"native"
            self.assertEqual(ndfd.fetch("https://example.invalid/archive", path), b"")
            self.assertEqual(get.call_args.kwargs["headers"], {"Range":"bytes=0-0"})
            self.assertFalse(path.exists())

    def archive(self):
        sky = GridSky.__new__(GridSky)
        issued = np.repeat([10000, 14000], 3)
        ref = np.repeat([10500, 15500], 3)
        ready = np.array([10500, 10500, 10500, 15500, 15500, 19000])
        targets = np.tile([20000, 30800, 52400], 2)
        values = np.repeat(np.array([[.1], [.3], [.8], [.5], [.7], [.9]]), len(SITES), axis=1)
        sky.index(issued, ref, ready, targets, values)
        return sky

    def test_inner_reference_time_can_exclude_newer_bulletin(self):
        sky = self.archive()
        y, times = sky.lookup([16500, 18000], [25400, 25400], 30)
        np.testing.assert_allclose(y[:, 0], [.2, .6])
        self.assertEqual(times.tolist(), [[10000, 10500, 10500], [14000, 15500, 15500]])

    def test_large_gap_and_forecasts_outside_valid_times_stay_missing(self):
        sky = self.archive()
        y, times = sky.lookup([20000] * 3, [19000, 45000, 53000], 30)
        self.assertTrue(np.isnan(y).all())
        self.assertTrue((times == -1).all())

    def test_native_field_with_later_release_falls_back_to_earlier_version(self):
        sky = self.archive()
        y, times = sky.lookup([20000], [52400], 30)
        self.assertAlmostEqual(float(y[0, 0]), .8, places=6)
        self.assertEqual(int(times[0, 0]), 10000)

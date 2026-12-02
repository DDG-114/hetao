import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from open_solar.contest_clock import WeatherOnly, source_hours
from open_solar.data import Site


class ContestWeatherClockTests(unittest.TestCase):
    def test_only_first_day_of_each_native_forecast_is_read(self):
        start = np.array([240] * 5)
        offsets = np.array([0, 23, 24, 47, 71])
        _, previous = source_hours(start, offsets, "previous")
        _, current = source_hours(start, offsets, "midnight")
        self.assertEqual(previous.tolist(), [216, 239, 216, 239, 239])
        self.assertEqual(current.tolist(), [240, 263, 240, 263, 263])

    def test_evaluation_meter_enters_labels_only(self):
        n = 24 * 100
        dates = pd.date_range("2013-01-01", periods=n+72, tz="UTC", freq="h")
        physical = np.full((len(dates), 5), .7, dtype=np.float32)
        weather = np.ones((len(dates), 12), dtype=np.float32)
        site = Site("gefcom", 1, 1., dates, np.zeros(len(dates)), n, 3600, physical, ecmwf=weather)
        changed = site.power.copy()
        changed[site.cuts[0]:] = .89
        modified = replace(site,power=changed)
        for clock in ("midnight", "previous"):
            a = WeatherOnly(site,[site],clock).build("d1","test","export")
            b = WeatherOnly(modified,[modified],clock).build("d1","test","export")
            pd.testing.assert_frame_equal(a[1],b[1])
            pd.testing.assert_frame_equal(a[2],b[2])
            self.assertFalse(a[0].truth.equals(b[0].truth))
            self.assertTrue((a[0].weather_cycle_utc <= a[0].issue_utc).all())

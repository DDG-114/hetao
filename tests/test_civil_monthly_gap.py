import unittest

import pandas as pd

from open_solar.threshold_gap import local_day_mask


class LocalMidnightTests(unittest.TestCase):
    def test_observed_spring_and_autumn_on_the_sydney_clock(self):
        for midnight, hours in (("2013-10-06", 23), ("2014-04-06", 25), ("2014-04-07", 24)):
            with self.subTest(midnight=midnight):
                first = pd.Timestamp(midnight, tz="Australia/Sydney").tz_convert("UTC")
                origins = pd.Series([first - pd.Timedelta(hours=1)] * 72)
                targets = pd.Series(pd.date_range(first, periods=72, freq="h"))
                self.assertEqual(local_day_mask(origins, targets).tolist(), [True] * hours + [False] * (72 - hours))

    def test_rejects_forecasts_with_different_start_hour(self):
        origin = pd.Series([pd.Timestamp("2014-04-06 16:00", tz="UTC")])
        with self.assertRaisesRegex(ValueError, "midnight"):
            local_day_mask(origin, origin + pd.Timedelta(hours=1))

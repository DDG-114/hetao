"""Check the registered cloud-weather states and fixed daylight normalization."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from open_solar.cloud_error import Experiment


class CloudErrorTest(unittest.TestCase):
    def setUp(self):
        self.experiment=Experiment.__new__(Experiment)
        self.experiment.registration=json.loads(Path(__file__).with_name("registration.json").read_text())

    def test_only_available_weather_defines_the_regime(self):
        weather=pd.DataFrame({"band_window_transmission":[.8,.4,np.nan], "point_transmission":[.6,.35,np.nan],
                              "band_centered_transmission":[.8,.45,np.nan],"band_window_transmission_revision":[0.,.10,np.nan],
                              "point_weather_revision":[.05,.22,np.nan],"six_transmission":[.6,.35,np.nan],
                              "taf_cloud_reported":[.2,.75,np.nan],"taf_change_cloud_reported":[.3,.80,np.nan]})
        features, labels=self.experiment.weather(weather)
        np.testing.assert_array_equal(labels,[1,4,3])
        np.testing.assert_array_equal(features.cloud_error_transmission_source_count,[2,2,0])
        self.assertTrue(np.isnan(features.cloud_error_transmission_consensus.iloc[2]))

    def test_large_error_requires_both_registered_floors(self):
        weather=pd.DataFrame({"point_clear":[.03,.15,.8]})
        daylight,tail,is_day=self.experiment.scale(weather)
        np.testing.assert_allclose(daylight,[.22,.22,.8])
        np.testing.assert_allclose(tail,[.12/.22,.12/.22,.4])
        np.testing.assert_array_equal(is_day,[False,True,True])

    def test_balance_never_amplifies_a_near_empty_weather_state(self):
        applied,shares=self.experiment.weighted_regimes(np.array([0,0,1,1,2]),np.array([4.,8.,4.,4.,.2]))
        self.assertAlmostEqual(shares.sum(),1.)
        self.assertLess(applied[0],applied[1])
        self.assertEqual(applied[2],1.)
        self.assertTrue(((applied>=.75)&(applied<=1.6)).all())


if __name__=="__main__":
    unittest.main()

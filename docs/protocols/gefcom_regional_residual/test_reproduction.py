"""Exercise the public reconstruction with a small synthetic three-site forecast grid."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from open_solar.regional_residual import Experiment, GEOMETRY, KEYS
from paired_audit import OUTPUT


class RegionalReproductionTest(unittest.TestCase):
    def setUp(self):
        registration = json.loads(Path(__file__).with_name("registration.json").read_text())
        self.experiment = Experiment.__new__(Experiment)
        self.experiment.fields = registration["forecast_fields"]
        self.experiment.scale = registration["scale"]
        self.experiment.rank = registration["rank"]
        self.meta = pd.DataFrame({"issue_utc": [0]*3 + [3600]*3,
                                  "target_start_utc": [3600]*3 + [7200]*3,
                                  "step": [2]*6, "zone": [1,2,3]*2,
                                  "truth": [.3,.7,np.nan,.5,.8,.4]})
        values = np.array([.30,.55,.65,.80,.85,.90], dtype=np.float32)
        self.weather = pd.DataFrame({field:values for field in self.experiment.fields+GEOMETRY})
        self.weather["point_transmission"] = [0.1,0.35,0.45,0.6,0.65,0.7]

    def test_group_replay_without_observed_peer(self):
        first = self.experiment.context(self.meta,self.weather)
        alternate = self.meta.assign(truth=np.nan)
        pd.testing.assert_frame_equal(first, self.experiment.context(alternate,self.weather))
        np.testing.assert_allclose(first.regional_band_window_transmission_mean, [.50,.85], atol=1e-7)
        np.testing.assert_allclose(first.regional_band_window_transmission_range, [.35,.10], atol=1e-7)
        np.testing.assert_allclose(first.regional_model_disagreement, [.20,.20], atol=1e-7)
        self.assertEqual(first.index.names, KEYS)

    def test_missing_or_duplicate_weather_source_is_rejected(self):
        alternatives = [self.meta.iloc[:-1], self.meta.assign(zone=[1,1,3,1,2,3])]
        for invalid in alternatives:
            with self.subTest(rows=len(invalid)):
                with self.assertRaisesRegex(ValueError, "all three"):
                    self.experiment.context(invalid,self.weather.loc[invalid.index])

    def test_rank_learning_and_prediction_alignment(self):
        context = self.experiment.context(self.meta,self.weather)
        contexts = pd.concat([context]*45, ignore_index=True)
        ranks = self.experiment.rank_fit(contexts)
        replay = self.experiment.rank_apply(contexts,ranks)
        self.assertEqual(len(contexts),len(replay))
        for key in self.experiment.rank["columns"]:
            self.assertIn(key+"_rank",replay)
            self.assertTrue(replay[key+"_rank"].between(0,1).all())
        self.assertIn("ranked_shared_plus_local",OUTPUT)
        transmission = replay.regional_point_transmission_mean_rank
        self.assertLess(transmission.iloc[0],transmission.iloc[1])
        local,index = self.experiment.row_predictors(self.meta,self.weather,["point_transmission"],context)
        np.testing.assert_array_equal(index,[0,0,0,1,1,1])
        np.testing.assert_allclose(local.regional_point_transmission_mean,[.30]*3+[.65]*3,atol=1e-7)


if __name__ == "__main__":
    unittest.main()

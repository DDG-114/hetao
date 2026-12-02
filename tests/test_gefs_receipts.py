import tempfile
import unittest
from pathlib import Path

import numpy as np

from open_solar.gefs_risk_inputs import EnsembleWeather


class EnsembleArchiveTests(unittest.TestCase):
    def test_only_original_object_receipts_before_the_cutoff_are_admitted(self):
        day = 18600 * 86400
        orig = day + 7 * 3600
        before, after = orig - 2700, orig + 1
        data = np.zeros((1, 4, 2, 3, 3))
        data[:, :, 0] = 20
        data[:, :, 1] = 700
        published = np.broadcast_to([before, after], (1, 4, 2))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "weather.npz"
            np.savez(file, cycle=[day], leads=[12, 18, 24, 30], members=["c00", "p08"],
                     sites=["roof", "west_offshore", "northwest"], variables=["precipitation", "cloud", "shortwave"],
                     weather=data, received_utc=published)
            archive = EnsembleWeather(file)
            issue = np.array([orig])
            target = np.array([day + 22 * 3600 + 450])
            value, stamp = archive.lookup(issue, target, 0)
            np.testing.assert_equal(value.reshape(3, 6)[:, :3], np.full((3, 3), 20.))
            self.assertTrue(np.isnan(value.reshape(3, 6)[:, 3:]).all())
            np.testing.assert_array_equal(stamp, [before])

            value, stamp = archive.lookup(issue, target, 60)
            self.assertTrue(np.isnan(value).all())
            np.testing.assert_array_equal(stamp, [-1])


if __name__ == "__main__":
    unittest.main()

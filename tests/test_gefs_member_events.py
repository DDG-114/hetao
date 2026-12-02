import tempfile
import unittest
from pathlib import Path

import numpy as np

from open_solar.gefs_member_model import MemberWeather


class MemberEventTests(unittest.TestCase):
    def test_cross_period_probabilities_exclude_late_received_pair(self):
        t0 = 18127 * 86400
        issue = t0 + 6 * 3600 + 2700
        end = t0 + 21 * 3600
        data = np.zeros((1,4,4,3,3),dtype=np.float32)
        stamps = np.full((1,4,4),issue-3600,dtype=np.int64)
        # Two members show upwind rain but one was received too late at the earlier lead.
        data[0,1,:,2,0] = [1.,1.,0.,0.]
        stamps[0,1,1] = issue+1
        data[0,2,:,0,0] = [1.,1.,0.,0.]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"archive.npz"
            np.savez(p,cycle=[t0],leads=[12,18,24,30],members=["c00","p01","p08","p15"],
                     sites=["roof","west_offshore","northwest"],variables=["precipitation","cloud","shortwave"],
                     weather=data,received_utc=stamps)
            model = MemberWeather(p,events=True,member_count=4)
            output, available = model.lookup(np.array([issue]),np.array([end]),0)
            np.testing.assert_allclose(output[0,-2:], [1/3,0])
            np.testing.assert_equal(available, [issue-3600])


if __name__=="__main__":
    unittest.main()

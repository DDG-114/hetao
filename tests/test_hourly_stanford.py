import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.hourly_flux import HourlyFlux
from open_solar.stanford_hourly import local_slot, past_bias
from open_solar.recent_flux import ShortFlux


class HourlyIrradianceContract(unittest.TestCase):
    def test_short_cycle_updates_stop_at_forecast_end_and_respect_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"short.csv"
            hour=3600
            rows=[{"cycle_utc":c*hour,"lead_h":h,"flux_point":value+h,
                   "flux_area_mean":value+h,"flux_area_sd":5.}
                  for c,value in ((1,100),(2,200),(3,300)) for h in range(9,19)]
            pd.DataFrame(rows).to_csv(path,index=False)
            archive=ShortFlux(path)
            issue=np.array([6*hour-1,6*hour,6*hour,6*hour,6*hour,7*hour])
            targets=np.array([17,17,20,21,27,18])*hour
            values,cycle,direct,valid,extra=archive.lookup(issue,targets,4)
            np.testing.assert_equal(values[:,0],[116,215,218,218,np.nan,315])
            np.testing.assert_equal(cycle,np.array([1,2,2,2,0,3])*hour+[0,0,0,0,-1,0])
            np.testing.assert_equal(direct,[True,True,True,False,False,True])
            self.assertEqual(valid[3],20*hour)
            self.assertEqual(extra[3],1.)
            slower=archive.lookup(np.array([6*hour+2700,7*hour+2700]),np.array([16,16])*hour,6)
            np.testing.assert_equal(slower[1],[-1,hour])

    def test_interpolation_cannot_use_a_future_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"wx.csv"
            rows = [{"cycle_utc":c,"lead_h":h,"flux_point":v,"flux_area_mean":v,"flux_area_sd":v}
                    for c,base in ((0,10),(86400,70)) for h,v in ((12,base),(13,base+4))]
            pd.DataFrame(rows).to_csv(f,index=False)
            archive = HourlyFlux(f)
            hour = 3600
            values,cycles = archive.lookup(np.array([4*hour-1,4*hour,86400+4*hour]),
                                      np.array([12.5*hour,12.5*hour,86400+12.5*hour]))
            np.testing.assert_equal(values[:,0],[np.nan,12.,72.])
            np.testing.assert_array_equal(cycles,[-1,0,86400])

    def test_adding_future_errors_cannot_change_a_past_forecast(self):
        target = int(pd.Timestamp("2019-09-15 19:00Z").timestamp())
        issue = target-12*3600
        slot = local_slot([target])[0]
        histories = pd.DataFrame([{"slot":slot,"end_utc":issue-i*86400,"relative_error":.12,"trans":.8}
                            for i in (4,3,2,1,0)])
        meta = pd.DataFrame({"issue_utc":[issue],"target_start_utc":[target]})
        args = (meta,np.array([.7]),np.array([.8]))
        before = past_bias(*args,histories)
        after = past_bias(*args,pd.concat([histories,pd.DataFrame([{"slot":slot,"end_utc":issue+1,
                                                        "relative_error":-10000.,"trans":.8}])]))
        for a,b in zip(before,after):
            np.testing.assert_equal(a,b)
        self.assertAlmostEqual(before[0][0],.7*.12)
        self.assertEqual(before[1][0],issue)
        self.assertEqual(before[2][0],5)

from datetime import datetime, timezone
import unittest

import numpy as np
import pandas as pd

from open_solar.point_matrix import PointForecast, SITES, LOCATIONS, decode


class PointMatrixTests(unittest.TestCase):
    def test_missing_radiation_keeps_issued_baseline(self):
        from open_solar.point_model import estimates
        x = pd.DataFrame({"point_cloud":[.7,.7],"roof_amplitude":[.8,.8],"point_transmission":[.5,.5]})
        prior = pd.DataFrame({"previous_hourly":[.6,.6],"previous_discussion":[.58,.58],"irradiance_ratio":[np.nan,.9]})
        result = estimates(x,prior,{})
        np.testing.assert_allclose(result.point_adjustment,[.6,.6+.55*.8*(.5-.9)])

    @staticmethod
    def report():
        header = ["FOUS56 KMTR 170101","PFMMTR","600 PM PDT Mon Sep 16 2019"]
        utc = [(21+3*i)%24 for i in range(22)]
        local = [(h-7)%24 for h in utc]
        row = lambda label, values: label.ljust(14)+" ".join(str(v).rjust(2) for v in values)
        for name,coord in zip(SITES,LOCATIONS):
            header.extend([name+"-County CA",f"{coord[0]:.2f}N {abs(coord[1]):.2f}W Elev. 30 ft",
                "600 PM PDT Mon Sep 16 2019","","Date          Mon 09/16/19      Tue 09/17/19",
                row("PDT 3hrly",[f"{h:02d}" for h in local]),row("UTC 3hrly",[f"{h:02d}" for h in utc]),"",
                row("Temp",["","",64]+[60]*19),row("Clouds",["","","B1","B2"]+["OV"]*18),
                "Date           09/19/19"])
        return ("\n".join(header)+"\n").encode()

    def test_real_format_with_unfilled_early_columns(self):
        nominal = datetime(2019,9,17,1,tzinfo=timezone.utc)
        clocks,first,weather = decode(self.report(),nominal)
        self.assertEqual(max(clocks),int(nominal.timestamp())+60)
        self.assertEqual(first,int(datetime(2019,9,16,21,tzinfo=timezone.utc).timestamp()))
        self.assertTrue(np.isnan(weather[0,:2,0]).all())
        np.testing.assert_allclose(weather[:,2:4,0],np.broadcast_to([.595,.78],(3,2)),rtol=1e-6)
        self.assertEqual(weather[0,2,1],64)
        raw = PointForecast.__new__(PointForecast)
        raw.issued = np.array([max(clocks)])
        raw.first = np.array([first])
        raw.weather = weather[None,...]
        issue = np.array([max(clocks)+30*60])
        target = np.array([first+int(2.5*10800)])
        field,stamp = raw.lookup(issue,target,30)
        self.assertAlmostEqual(field[0,0,0],(.595+.78)/2,places=6)
        self.assertEqual(stamp.item(),max(clocks))
        delayed,stamp = raw.lookup(issue-1,target,30)
        self.assertTrue(np.isnan(delayed).all())
        self.assertEqual(stamp.item(),-1)

    def test_rejects_corrected_or_conflicting_dates(self):
        t = datetime(2019,9,17,1,tzinfo=timezone.utc)
        with self.assertRaises(ValueError):
            decode(self.report().replace(b"KMTR 170101",b"KMTR 170101 CCA"),t)
        with self.assertRaises(ValueError):
            decode(self.report().replace(b"Mon 09/16/19",b"Mon 08/16/19"),t)

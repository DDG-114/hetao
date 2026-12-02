import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.airport import AirportReports, STATIONS, cloud_fields
from open_solar.panel import panel_irradiance


class PanelAndCloudContract(unittest.TestCase):
    def test_reception_buffer_and_corrected_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"reports.csv"
            rows = []
            for code in STATIONS:
                for hour, report in ((9,"FEW030"),(10,"OVC005"),(11,"COR OVC002")):
                    rows.append(dict(station=code,valid=f"2013-05-01 {hour:02}:00",
                         metar=f"{code} 01{hour:02}00Z 15005KT 9999 {report} 17/12 Q1020",
                         tmpc=17,dwpc=12,drct=150,sknt=5,vsby=6.2))
            pd.DataFrame(rows).to_csv(path,index=False)
            archive = AirportReports(path)
            issue = int(pd.Timestamp("2013-05-01 11:00Z").timestamp())
            feats, latest = archive.lookup(np.array([issue-1,issue,issue+3600,issue+6*3600]))
            np.testing.assert_equal(latest,[issue-7200,issue-3600,issue-3600,-1])
            np.testing.assert_equal(feats["airport_YSCB_low"],[.1875,1.,1.,np.nan])
            _, later = archive.lookup(np.array([issue+3600]),180)
            self.assertEqual(later[0],issue-7200)

    def test_cavok_only_constrains_low_cloud(self):
        low,middle,high,total,ceiling,cavok = cloud_fields("YSCB 010900Z 12003KT CAVOK")
        self.assertEqual((low,cavok),(0.,1.))
        self.assertTrue(np.isnan([middle,high,total,ceiling]).all())
        low,_,high,total,ceiling,_ = cloud_fields("YSCB 010900Z SCT030 BKN200")
        self.assertEqual((low,high,total,ceiling),(.4375,.75,.75,20.))

    def test_east_and_west_arrays_reverse_their_morning_difference(self):
        sun = np.array([[.8,0.,.6],[-.8,0.,.6],[.7,0.,-.2]])
        ghi = np.array([580.,580.,0.])
        a = panel_irradiance(sun,np.array([180]*3),1,ghi,293.15,2.)[1]
        b = panel_irradiance(sun,np.array([180]*3),2,ghi,293.15,2.)[1]
        self.assertGreater(a[0],b[0])
        self.assertLess(a[1],b[1])
        self.assertEqual((a[2],b[2]),(0.,0.))

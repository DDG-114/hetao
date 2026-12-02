import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from open_solar.cloud_motion import CloudArchive, LAT, LON, TILES, SatelliteInputs, smooth, tile_motion
from open_solar.taf import TerminalArchive, clock_token, parse


class TerminalForecastTiming(unittest.TestCase):
    @staticmethod
    def clock(day,hour,minute=0):
        return int(datetime(2019,2,day,hour,minute,tzinfo=timezone.utc).timestamp())

    def test_calendar_rollover_and_end_of_day(self):
        anchor=datetime(2019,1,31,23,tzinfo=timezone.utc)
        self.assertEqual(clock_token("010030",anchor,minutes=True).timestamp(),self.clock(1,0,30))
        self.assertEqual(clock_token("3124",anchor).timestamp(),self.clock(1,0))

    def test_amendment_expiry_and_cancellation(self):
        first=parse("KSFO","TAF_201901312340","FTUS46 KMTR 312340 TAF KSFO 312340Z 0100/0124 27005KT P6SM SKC "
                    "TEMPO 0102/0104 BKN010 FM010600 26008KT P6SM BKN020")
        later=parse("KSFO","TAF_201902010050","FTUS46 KMTR 010050 TAF AMD KSFO 010051Z 0100/0124 27004KT 4SM OVC005")
        cancelled=parse("KSFO","TAF_201902010400","FTUS46 KMTR 010400 TAF AMD KSFO 010400Z CNL")
        self.assertEqual(later[0],self.clock(1,0,51))
        self.assertIsNone(cancelled[1])
        arc=TerminalArchive.__new__(TerminalArchive)
        times,rows=zip(first,later,cancelled)
        arc.stations={"KSFO":(np.array(times),rows)}
        issue=np.array([self.clock(1,1,10),self.clock(1,1,11),self.clock(1,4,20),self.clock(1,1,10),self.clock(1,1,10)])
        target=np.array([self.clock(1,3),self.clock(1,3),self.clock(1,6),self.clock(2,0),self.clock(1,7)])
        fields,used,end=arc.lookup(issue,target,20)
        np.testing.assert_equal(fields["KSFO_low"],[0.,1.,np.nan,np.nan,.75])
        np.testing.assert_equal(fields["KSFO_temporary_low"],[.75,0.,np.nan,np.nan,0.])
        np.testing.assert_array_equal(used,[times[0],times[1],-1,-1,times[0]])
        self.assertEqual(end[0],self.clock(2,0))


class GeostationaryScanTiming(unittest.TestCase):
    def test_satellite_and_airport_have_independent_observation_delays(self):
        def init(self,*args):
            self.delay=60
        with patch("open_solar.cloud_motion.JapanInputs.__init__",init):
            for minutes in (90,180):
                x=SatelliteInputs(None,[],None,[],None,None,[],None,[],minutes)
                self.assertEqual(x.delay,60)
                self.assertEqual(x.ir_delay,minutes)

    def test_cloud_moves_with_the_sign_of_the_displacement(self):
        rng=np.random.default_rng(114)
        im=gaussian_filter(rng.normal(0,40,(len(LAT),len(LON))),1.)
        after=np.roll(im,shift=(1,-2),axis=(0,1))
        calculated=tile_motion(im,after,1.)
        np.testing.assert_equal(calculated[:,:2],np.tile([1.,-2.],(len(TILES),1)))
        self.assertTrue((calculated[:,2]>.98).all())

    def test_masked_image_and_future_scan(self):
        missing=np.full((len(LAT),len(LON)),255,dtype=np.uint8)
        self.assertTrue(np.isnan(smooth(missing,1.)).all())
        cube=np.stack([np.full_like(missing,100),np.full_like(missing,190)])
        ar=CloudArchive.__new__(CloudArchive)
        ar.times=np.array([36000,39600])
        ar.raw=ar.anomaly=ar.wide=cube
        ar.flow=np.full((2,len(TILES),3),np.nan,dtype=float)
        issues=np.array([41399,41400,44999,45000,65000])
        midpoints=issues+1800
        result,current,adv,stamp=ar.features(issues,midpoints,[[16,16]],90)
        np.testing.assert_equal(stamp,[-1,36000,36000,39600,-1])
        self.assertTrue(np.isnan(adv).all())
        self.assertAlmostEqual(current[1],100*100/254,places=4)
        ar.anomaly[1]=220
        changed=ar.features(issues,midpoints,[[16,16]],90)[0]
        for k in result:
            np.testing.assert_equal(result[k][:3],changed[k][:3])

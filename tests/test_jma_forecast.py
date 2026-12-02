import unittest

import numpy as np

from open_solar.jma_inputs import JapanForecast, cloud_transmission


class JapanAvailability(unittest.TestCase):
    def test_both_interpolation_endpoints_must_have_been_received(self):
        hour = 3600
        archive = JapanForecast.__new__(JapanForecast)
        archive.cycles = np.array([12,36])*hour
        archive.available = np.array([[15,19,16,16,16],[39]*5])*hour
        weather = np.full((2,5,1,7),75.)
        weather[1] = 50.
        issue = np.array([17,18,19,23,42])*hour
        target = np.array([26,26,26,50,50])*hour
        result,cycle,received = archive.lookup(issue,target,weather)
        np.testing.assert_equal(result[:,0,0],[np.nan,np.nan,75.,np.nan,50.])
        np.testing.assert_equal(cycle,[-1,-1,12*hour,-1,36*hour])
        np.testing.assert_equal(received,[-1,-1,19*hour,-1,39*hour])

    def test_low_cloud_has_more_effect_than_equal_high_cloud(self):
        w = np.zeros((3,7))
        w[0,4],w[1,6] = 80.,80.
        t = cloud_transmission(w)
        self.assertLess(t[0],t[1])
        self.assertLess(t[1],t[2])

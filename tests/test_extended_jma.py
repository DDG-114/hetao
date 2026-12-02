import unittest

import numpy as np

from open_solar.jma_cycles import CycleArchive, LEADS, NAMES


class ExtendedForecastTests(unittest.TestCase):
    def setUp(self):
        self.archive = CycleArchive.__new__(CycleArchive)
        hour = 3600
        self.archive.cycle = np.array([0,12*hour])
        self.archive.available = np.array([np.full(len(LEADS),t+4*hour) for t in self.archive.cycle])
        self.archive.weather = np.zeros((2,len(LEADS),3,len(NAMES)),np.float32)
        for model in range(2):
            for slot,h in enumerate(LEADS):
                self.archive.weather[model,slot] = h+100*model+np.arange(3)[:,None]

    def lookup(self,issue_h,target_h):
        return self.archive.lookup(np.array([issue_h*3600]),np.array([target_h*3600]),np.array([0,2]))

    def test_latest_and_interpolation_share_one_cycle(self):
        values,cycles,received = self.lookup(19,39)
        np.testing.assert_allclose(values[0,:,0],[127,129])
        self.assertEqual(cycles.item(),12*3600)
        self.assertEqual(received.item(),16*3600)

    def test_missing_or_late_bracket_falls_back_as_one_pair(self):
        for arrival in (-1,22*3600):
            with self.subTest(arrival=arrival):
                self.archive.available[1,LEADS.index(30)] = arrival
                values,cycles,received = self.lookup(19,39)
                np.testing.assert_allclose(values[0,:,0],[39,41])
                self.assertEqual(cycles.item(),0)
                self.assertEqual(received.item(),4*3600)

    def test_initialisation_buffer_and_outside_forecast(self):
        values,cycles,_ = self.lookup(17,39)
        self.assertEqual(cycles.item(),0)
        self.assertEqual(values[0,0,0],39)
        values,cycles,received = self.lookup(19,105)
        self.assertTrue(np.isnan(values).all())
        self.assertEqual((cycles.item(),received.item()),(-1,-1))

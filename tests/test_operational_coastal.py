import unittest

import numpy as np

from open_solar.coastal_weather import CoastalArchive
from open_solar.jma import NAMES
from open_solar.sixhour_weather import Forecast, LEADS


class OperationalWeatherTests(unittest.TestCase):
    def test_recent_jma_cycle_revision_and_late_endpoint(self):
        wx = Forecast.__new__(Forecast)
        wx.cycle = np.array([0,6,12,18])*3600
        wx.available = np.tile(wx.cycle[:,None]+4*3600,(1,len(LEADS)))
        wx.weather = np.zeros((4,len(LEADS),2,len(NAMES)),np.float32)
        for i in range(4):
            wx.weather[i] = (i*100+LEADS)[:,None,None]
        issue,target=np.array([25*3600]),np.array([28*3600])
        new,cycle,_=wx.lookup(issue,target,[1])
        previous,old,_=wx.lookup(issue-6*3600,target,[1])
        self.assertEqual(cycle.item(),18*3600)
        self.assertEqual(old.item(),12*3600)
        self.assertEqual((new[0,0,0],previous[0,0,0]),(310,216))
        wx.available[3,1]=26*3600
        fallback,cycle,_=wx.lookup(issue,target,[1])
        self.assertEqual(cycle.item(),12*3600)
        self.assertEqual(fallback[0,0,0],216)

    def test_hourly_interpolation_picks_only_the_permitted_regional_cycle(self):
        wx=CoastalArchive.__new__(CoastalArchive)
        wx.cycles=np.array([0,18,24,42])*3600
        wx.data=np.zeros((4,36,1,1,1),np.float32)
        for i in range(4):wx.data[i]=(100*i+np.arange(1,37))[:,None,None,None]
        issue,target=np.array([30*3600]),np.array([int(42.5*3600)])
        new,clock=wx.lookup(issue,target,0,6)
        earlier,old=wx.lookup(issue,target,18,6)
        self.assertEqual((clock.item(),old.item()),(24*3600,18*3600))
        self.assertEqual((new.item(),earlier.item()),(218.5,124.5))
        not_yet,clock=wx.lookup(issue-1,target,0,6)
        self.assertTrue(np.isnan(not_yet).all())
        self.assertEqual(clock.item(),-1)

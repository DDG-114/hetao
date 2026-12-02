import unittest

import numpy as np
import pandas as pd

from open_solar.data import Site
from open_solar.mos import FIELDS, MAX_LEAD, Series
from open_solar.sequence import CONFIG, Sequences


class StationForecastTest(unittest.TestCase):
    def test_same_cycle_bracket_and_fallback(self):
        hour = 3600
        cycles = np.array([0,6])*hour
        values = np.full((2,MAX_LEAD+1,len(FIELDS)),np.nan,np.float32)
        values[0,12],values[0,15] = .2,.8
        values[1,6],values[1,9] = .8,1.
        s = Series(cycles,values)
        target = np.full(3,13.5*hour)
        actual,cycle,gap = s.lookup(np.array([11.99,12,5])*hour,target,6)
        np.testing.assert_allclose(actual[:,0],[.5,.9,np.nan],atol=1e-6)
        np.testing.assert_equal(cycle,[0,6*hour,-1])
        np.testing.assert_equal(gap,[3,3,-1])
        # Dropping the new cycle's right endpoint forces the complete earlier forecast.
        values[1,9] = np.nan
        values[1,12] = .99
        actual,cycle,_ = Series(cycles,values).lookup(np.array([12])*hour,target[:1],6)
        np.testing.assert_allclose(actual[0,0],.5)
        self.assertEqual(cycle[0],0)


class EmptyGrid:
    def __init__(self, japanese=False):
        self.japanese = japanese
        self.values = self.fields = np.zeros((1,5,1,7 if japanese else 5),np.float32)

    def lookup(self,issue,midpoint,grid):
        data = np.full((len(issue),1,grid.shape[-1]),np.nan,np.float32)
        old = np.full(len(issue),-1,np.int64)
        return (data,old,old) if self.japanese else (data,data[:,:,0],old)


class ExactWindowTest(unittest.TestCase):
    def test_issue_and_prior_boundary(self):
        hours = pd.date_range("2013-01-01",periods=1200,freq="h",tz="UTC")
        length = 1100
        solar = np.full((len(hours),5),.4)
        weather = np.zeros((len(hours),12),np.float32)
        weather[:,2],weather[:,7] = 100000,285
        sites = [Site("gefcom",k,1.,hours,np.full(len(hours),.35),length,3600,solar,ecmwf=weather) for k in (1,2,3)]
        cells = [([0],[0])]*3
        for mode,(n_history,n_target) in CONFIG.items():
            def build():
                return Sequences(sites,EmptyGrid(),EmptyGrid(True),cells,mode,"val")
            original = build()
            issue = original.issue[0]
            changed = [issue-n_history-1,issue,issue+1]
            sites[0].power[changed] = 10.
            updated = build()
            np.testing.assert_equal(updated.history[0],original.history[0])
            np.testing.assert_equal(updated.future[0],original.future[0])
            np.testing.assert_equal(updated.baseline[0],original.baseline[0])
            self.assertEqual(updated.history.shape[1],n_history)
            self.assertEqual(updated.future.shape[1],n_target)
            sites[0].power[changed] = .35


if __name__=="__main__":
    unittest.main()

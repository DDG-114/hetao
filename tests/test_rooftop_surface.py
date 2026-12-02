import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from open_solar.roof_model import fit_surface


class StanfordSurface(unittest.TestCase):
    def test_uses_only_the_same_meter_from_two_prior_years(self):
        called=[]
        def observations(path,year):
            called.append((path.name,year))
            n=len(pd.date_range(f"{year}-01-01",f"{year+1}-01-01",inclusive="left",freq="15min",tz="America/Los_Angeles"))
            sample=np.full(n,np.nan)
            sample[::5]=.42 if year==2017 else .62
            return sample
        clock=pd.date_range("2019-09-01",periods=192,freq="15min",tz="America/Los_Angeles")
        with patch("open_solar.roof_model.measured_year",side_effect=observations):
            levels,latest,radius,n=fit_surface(Path("/data"),clock)
        self.assertEqual(called,[("2017_pv_raw.csv",2017),("2018_pv_raw.csv",2018)])
        self.assertTrue((levels[:,0]<=levels[:,1]).all())
        self.assertTrue(np.isfinite(radius).all() and (radius>0).all() and n>100)
        self.assertTrue((latest<=pd.Timestamp("2019-01-01",tz="America/Los_Angeles").timestamp()).all())

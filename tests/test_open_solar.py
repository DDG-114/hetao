import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.data import GFS, Site
from open_solar.cfs_model import RegionalForecast
from open_solar.features import Inputs, product, windows
from open_solar.flux_model import FluxArchive
from open_solar.multiyear import analog_features, measured_year
from open_solar.run import Scoring, save_predictions


def station(step=3600):
    day = 86400//step
    n = 50*day
    times = pd.date_range("2019-01-01", periods=n+3*day+2, freq=pd.Timedelta(seconds=step), tz="UTC")
    p = (.4+.3*np.sin(np.arange(len(times))*2*np.pi/day)).astype(float)
    solar = np.column_stack([p+.05]*5)
    weather = np.tile(np.arange(12, dtype=float), (len(p),1))
    return Site("gefcom" if step==3600 else "skippd", 1, 1., times, p, n, step, solar,
                ecmwf=weather if step==3600 else None)


class ForecastContract(unittest.TestCase):
    def test_new_observations_and_future_cycles_cannot_change_a_forecast(self):
        s = station()
        before = Inputs(s).build("d1", "val", "export")
        orig = windows(s,"d1","val","export")[0][0]
        s.power[orig:] = 50.
        midnight = orig+1
        s.ecmwf[midnight:] = 50000.
        after = Inputs(s).build("d1", "val", "export")
        count = product(s,"d1")[0]
        np.testing.assert_allclose(before[1].iloc[:count], after[1].iloc[:count], equal_nan=True)
        np.testing.assert_allclose(before[2].iloc[:count], after[2].iloc[:count])

    def test_quarter_hour_windows_and_daily_issue(self):
        s = station(900)
        issue, target, steps = windows(s,"d1","test","export")
        self.assertEqual(len(target)%288,0)
        self.assertEqual(s.time[target[0]].strftime("%H:%M"),"00:00")
        self.assertEqual(s.time[issue[0]].strftime("%H:%M"),"23:45")
        self.assertEqual(int(steps[:288].max()),287)
        self.assertEqual(product(s,"4h"),(16,12,16))
        self.assertEqual(product(s,"d1"),(288,0,96))

    def test_forecast_cycle_release_and_valid_hour(self):
        a = GFS.__new__(GFS)
        a.cycles = np.array([0,21600])
        a.latency = 6*3600
        a.data = np.ones((2,37,2)); a.data[1] = 9
        args = np.array([43199,43200])
        values, stamps = a.lookup(args,np.array([46800,46800]))
        np.testing.assert_array_equal(stamps,[0,21600])
        np.testing.assert_array_equal(values[:,0],[1,9])

    def test_shortwave_stays_within_a_released_cycle_and_measured_leads(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"flux.csv"
            pd.DataFrame([{"cycle_utc":t,"lead_h":h,"flux_point":h,"flux_area_mean":h,
                           "flux_area_sd":h} for t in (0,86400) for h in (12,14)]).to_csv(f,index=False)
            a=FluxArchive(f)
            hour=3600
            value,cycle=a.lookup(np.array([4*hour-1,4*hour,4*hour,86400+4*hour]),
                        np.array([13*hour,13*hour,33*hour,86400+13*hour]))
            np.testing.assert_equal(value[:,0],[np.nan,13.,np.nan,13.])
            np.testing.assert_array_equal(cycle,[-1,0,-1,86400])

    def test_australian_day_ahead_does_not_read_the_next_forecast_cycle(self):
        hour=3600
        f=RegionalForecast.__new__(RegionalForecast)
        f.cycles=np.array([12,36])*hour
        values=np.full((2,5,1,5),60.,dtype=float)
        values[1]=90.
        issue=np.array([17,23,23,42])*hour
        target=np.array([27,27,51,51])*hour
        actual,_,stamp=f.lookup(issue,target,values)
        np.testing.assert_equal(actual[:,0,0],[np.nan,60.,np.nan,90.])
        np.testing.assert_array_equal(stamp,[-1,12*hour,-1,36*hour])

    def test_months_get_equal_weight_and_missing_labels_have_no_score(self):
        meta = pd.DataFrame({"zone":[1]*5,"month":[1,1,1,2,3],"truth":[0.,0.,0.,1.,np.nan]})
        val = Scoring(meta).metrics(np.zeros(5))
        self.assertAlmostEqual(val["rmse_accuracy"],50.)
        self.assertAlmostEqual(val["mae_accuracy"],50.)

    def test_export_works_without_weather_time(self):
        s = station(900)
        meta, _, base = Inputs(s).build("near","val","score")
        with tempfile.TemporaryDirectory() as tmp, np.errstate(over="raise"):
            dest = Path(tmp)/"forecast.csv.gz"
            save_predictions(dest, meta, base["smart_persistence"],s,"near")
            saved=pd.read_csv(dest)
            self.assertTrue(saved.regional_cycle_utc.isna().all())
            self.assertEqual(saved.scored.sum(),len(meta))

    def test_seasonal_analogs_precede_issue(self):
        s=station(900)
        s.power=np.linspace(0,1,366*s.day+200)
        s.solar=np.tile(np.array([0,0,0,.5,.5]),(len(s.power),1))
        issue=np.array([365*s.day])
        target=issue+192
        before=analog_features(s,issue,target)
        s.power[issue[0]:]=99
        after=analog_features(s,issue,target)
        self.assertTrue(np.isfinite(before).all())
        np.testing.assert_array_equal(before,after)

    def test_repeated_autumn_meter_hour_is_marked_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"raw.csv"
            unique=pd.date_range("2018-11-04 00:00",periods=180,freq="min")
            repeated=unique[unique.hour==1]
            times=unique.append(repeated).sort_values()
            pd.DataFrame({"Date":times,"Huang_E4102_kW":15.}).to_csv(path,index=False)
            quarters=measured_year(path,2018)
            clock=pd.date_range("2018-01-01","2019-01-01",inclusive="left",freq="15min",tz="America/Los_Angeles")
            day=(clock.month==11)&(clock.day==4)
            self.assertTrue(np.isnan(quarters[day & (clock.hour==1)]).all())
            np.testing.assert_array_equal(quarters[day & ((clock.hour==0)|(clock.hour==2))],.5)


if __name__=="__main__":
    unittest.main()

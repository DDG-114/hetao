import unittest

import numpy as np

from open_solar.discussion import Discussions,clean
from open_solar.radar_model import RadarArchive


class IssueBoundaries(unittest.TestCase):
    def test_radar_completion_buffer_and_stale_scan(self):
        a=RadarArchive.__new__(RadarArchive)
        a.stop=np.array([1800,3600,5400])
        a.echo=np.array([[.2],[.4],[.8]])
        when=np.array([3599,3600,5500,14000])
        values,stamp=a.gather(when,30,0)
        np.testing.assert_equal(stamp,[-1,1800,3600,-1])
        np.testing.assert_allclose(values[:,0],[np.nan,.2,.4,np.nan])
        _,old=a.gather(when,30,60)
        np.testing.assert_equal(old,[-1,-1,-1,5400])

    def test_discussion_filters_text_and_age(self):
        a=Discussions.__new__(Discussions)
        a.times=np.array([1000,5000])
        a.texts=np.array(["first","second"],dtype=object)
        result,stamps=a.at(np.array([2799,2800,6799,6800,100000]),30)
        np.testing.assert_equal(stamps,[-1,1000,1000,5000,-1])
        self.assertEqual(result[2],"first")
        doc="HEADER\n.SYNOPSIS...Coastal stratus.\n&&\n\n.MARINE...Very large waves.\n&&\n\n.AVIATION...Ceilings will lift."
        txt=clean(doc)
        self.assertIn("coastal stratus",txt)
        self.assertIn("ceilings will lift",txt)
        self.assertNotIn("waves",txt)


if __name__=="__main__":
    unittest.main()

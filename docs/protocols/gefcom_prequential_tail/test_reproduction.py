"""Check forecast clocks and calibration behavior before a full GEFCom replay."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from prequential_tail import fit_prob_calibration, issue_boundary, partitions


class PrequentialTest(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(Path(__file__).with_name("registration.json").read_text())

    def test_first_formal_utc_and_sydney_products(self):
        for clock, product, expected in (("utc","4h","2013-04-01T00:00:00Z"),
                                         ("utc","d1","2013-03-31T23:00:00Z"),
                                         ("local","d1","2013-04-01T12:00:00Z")):
            stamp=pd.Timestamp(expected).timestamp()
            self.assertEqual(issue_boundary(self.config,clock,product,1),stamp)
        self.assertEqual(issue_boundary(self.config,"local","d1",15),pd.Timestamp("2014-06-01T13:00:00Z").timestamp())

    def test_training_calibration_and_selection_are_disjoint(self):
        begin=int(pd.Timestamp("2012-12-23T00:00:00Z").timestamp())
        issue=np.arange(begin,begin+90*86400,86400,dtype=np.int64)
        rows=pd.DataFrame({"issue_utc":issue,"target_end_utc":issue+48700})
        masks,clock=partitions(rows,self.config,"utc","d1",1,begin+7*86400)
        first,embargo,calibrate,select=clock
        train,cal,val=masks
        self.assertLessEqual(rows.target_end_utc[train].max(),calibrate)
        self.assertGreaterEqual(rows.issue_utc[cal].min(),calibrate)
        self.assertLessEqual(rows.target_end_utc[cal].max(),select)
        self.assertGreaterEqual(rows.issue_utc[val].min(),select)
        self.assertLessEqual(rows.target_end_utc[val].max(),embargo)
        self.assertEqual(first-embargo,36*3600)
        self.assertFalse((np.column_stack(masks).sum(1)>1).any())

    def test_calibration_rolls_back_to_smooth_prior_on_sparse_tail(self):
        counts=np.array([-1,0,0,0,1])
        prior=np.array([.08,.87,.05])
        p=np.tile(prior,(len(counts),1))
        method,weights,support=fit_prob_calibration(p,counts,prior,self.config)
        self.assertEqual(method,"smoothed_prior")
        np.testing.assert_array_equal(support,[1,3,1])
        self.assertTrue(np.isfinite(weights).all())
        event=np.repeat([-1,0,1],[24,160,20])
        p=np.tile(prior,(len(event),1))
        method,learner,_=fit_prob_calibration(p,event,prior,self.config)
        self.assertEqual(method,"multinomial")
        np.testing.assert_array_equal(learner.classes_,[-1,0,1])


if __name__ == "__main__":
    unittest.main()

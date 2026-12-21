import unittest
import numpy as np
from bid_study import D, elect, assignments, prepare, SURVEY_ARCSEC, SURVEY_WIDTH


class BidTests(unittest.TestCase):
    def setUp(self):
        self.ids = (np.arange(D.N)[:,None]+np.arange(1,D.K+1))[None]%D.N
        self.received = np.zeros_like(self.ids,bool)
        self.bids = np.zeros((1,D.N))
        self.bids[0,:3] = [1.,2.,3.]

    def test_directed_veto_does_not_forward(self):
        self.received[0,0,0] = True
        np.testing.assert_array_equal(np.flatnonzero(elect(self.bids,self.ids,self.received)),[1,2])
        self.received[0,1,0] = True
        np.testing.assert_array_equal(np.flatnonzero(elect(self.bids,self.ids,self.received)),[2])
        self.bids[0,2] = -1.
        np.testing.assert_array_equal(np.flatnonzero(elect(self.bids,self.ids,self.received)),[1])

    def test_equal_gain_tie_and_no_positive_gain(self):
        self.bids[:] = 0
        self.assertFalse(elect(self.bids,self.ids,self.received).any())
        self.bids[0,:2] = 1
        self.ids[0,1,0] = 0
        self.received[0,:2,0] = True
        np.testing.assert_array_equal(np.flatnonzero(elect(self.bids,self.ids,self.received)),[0])

    def test_blackout_and_nested_losses(self):
        seeds = np.arange(102100,102108)
        batch = prepare(seeds,SURVEY_ARCSEC,False,SURVEY_WIDTH)
        for target in range(2):
            _,roles = assignments(batch,seeds,target)
            np.testing.assert_array_equal(roles['independent'],roles['blackout'])
            self.assertTrue((roles['exchange']<=roles['partial']).all())
            self.assertTrue((roles['partial']<=roles['independent']).all())
            self.assertTrue((roles['random']<=roles['independent']).all())

    def test_invalid_credit(self):
        self.bids[0,1] = np.nan
        with self.assertRaises(ArithmeticError):
            elect(self.bids,self.ids,self.received)

import unittest
import numpy as np
import instrument as I
from visibility_credit import summarize,survey_batch,assign
from visibility_consensus import stable_bid,decide,CONFIRM
from visibility_audit import AUDIT
from visibility_study import STARTS
from mixed_roles import TRAIN


class VisibilityTests(unittest.TestCase):
    def test_signed_power_and_mask(self):
        baselines = np.array([[[[3.,4.,10.],[7.,1.,1.]]]])
        vis = np.array([[[0j,1e4j]]])
        valid = np.array([[[True,False]]])
        summary,count = summarize(baselines,vis,valid)
        np.testing.assert_allclose(summary[0],[5.,0.,-2*I.SIGMA**2])
        self.assertEqual(count[0],1)
        empty,_ = summarize(baselines,vis,~np.ones_like(valid))
        self.assertFalse(empty.any())

    def test_station_phase_and_unrelated_vehicles(self):
        rng = np.random.default_rng(62)
        baseline = rng.normal(size=(3,5,2,3))
        vis = rng.normal(size=(3,5,2))+1j*rng.normal(size=(3,5,2))
        valid = np.ones_like(vis,bool)
        reference = summarize(baseline,vis,valid)[0]
        vis[1:] *= 10.
        updated = summarize(baseline,vis*np.exp(.7j),valid)[0]
        np.testing.assert_allclose(updated[0],reference[0])

    def test_sign_fallback(self):
        actual = stable_bid(np.array([1.,2.,-2.]),np.array([2.,-1.,-1.]),
                            np.array([1.,3.,1.]),np.array([0.,-.5,.5]))
        np.testing.assert_array_equal(actual,[1.,-.5,.5])

    def test_reproducible_baselines_and_disjoint_starts(self):
        starts = np.concatenate([TRAIN,STARTS,AUDIT,CONFIRM])
        self.assertEqual(len(starts),len(set(starts)))
        seeds = np.arange(108000,108004)
        batch = survey_batch(seeds,0)
        original,_ = assign(batch,seeds,0)
        followup = decide(batch,seeds,0,seeds)
        for policy in ('short','signal','history'):
            np.testing.assert_array_equal(original[policy],followup[policy])

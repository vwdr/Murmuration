import unittest
import numpy as np
from mixed_roles import TRAIN,fit
from risk_credit import predict,forecast
from risk_study import STARTS,gate,subsets


class RiskTests(unittest.TestCase):
    def test_gate_cannot_recruit_losers(self):
        winners = np.array([True,True,False])
        mean = np.array([.01,.03,.07])
        active = gate(winners,mean,np.array([.01,.02,0.]))
        np.testing.assert_array_equal(active,[False,True,False])
        with self.assertRaises(ArithmeticError):
            gate(winners,mean,np.array([.01,np.nan,0.]))

    def test_control_includes_every_subset_once(self):
        winners = np.array([True,False,True,True])
        choices = np.stack(subsets(winners,2))
        np.testing.assert_array_equal(choices.sum(0),[2,0,2,2])
        np.testing.assert_array_equal(choices.sum(1),[2,2,2])
        self.assertEqual(len(np.unique(choices,axis=0)),3)
        np.testing.assert_array_equal(subsets(winners,0),[np.zeros_like(winners)])
        np.testing.assert_array_equal(subsets(winners,3),[winners])
        with self.assertRaises(ValueError):
            subsets(winners,4)

    def test_forecast_is_local(self):
        cues = np.random.default_rng(21).normal(size=(2,8,6))
        before = forecast(cues)
        cues[1] *= 3
        cues[0,2] *= 2
        for original,updated in zip(before,forecast(cues),strict=True):
            np.testing.assert_array_equal(original[0,0],updated[0,0])
        self.assertFalse(set(TRAIN)&set(STARTS))

    def test_ridge_offset(self):
        cues = np.random.default_rng(22).normal(size=(4,8,6))
        mean = predict(cues,fit(cues,np.full((4,8,2),-.04)))
        np.testing.assert_allclose(mean,-.04)

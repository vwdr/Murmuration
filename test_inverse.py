import unittest
from unittest.mock import patch
import numpy as np
import instrument as I
from inverse_bench import clean, PHOT_SIGMA_JY, fourier, predict, SKIES, CENTER
from inverse_cross import brightness_pair
from inverse_select import fold_ids, validation, FOLDS

ATOL_JY = 1e-12
BASELINE_M = 600.
FLUX_JY = .16


class InverseTest(unittest.TestCase):
    def test_zero_spacing_matches_repeated_visibility(self):
        uv = np.random.default_rng(42).uniform(-BASELINE_M,BASELINE_M,(80,2))/I.WAVE
        sky = np.zeros((I.PIX,I.PIX))
        sky[CENTER+5,CENTER-9] = FLUX_JY
        vis = predict(fourier(uv),sky)
        sigma = 2*PHOT_SIGMA_JY
        constrained,count = clean(uv,vis,sigma,FLUX_JY)
        explicit,n = clean(np.vstack([uv,np.zeros((4,2))]),np.r_[vis,[FLUX_JY]*4],sigma)
        self.assertEqual(count,n)
        self.assertGreater(count,0)
        self.assertEqual(constrained.argmax(),sky.argmax())
        np.testing.assert_allclose(constrained,explicit,rtol=0,atol=ATOL_JY)

    def test_flux_swap_preserves_noise(self):
        nominal = SKIES[0][2]
        signal = np.array([[.03+.08j]])
        noise = np.array([[.015-.01j]])
        offset = .004
        observation = np.zeros((1,2)),np.array([nominal]),signal,noise,np.array([nominal+offset])
        with patch('inverse_cross.observe',return_value=observation):
            for flux,_,sky,vis,phot in brightness_pair(0,'original',0):
                self.assertAlmostEqual(sky.sum(),flux)
                np.testing.assert_allclose(vis-signal*(flux/nominal),noise,rtol=0,atol=ATOL_JY)
                self.assertAlmostEqual(phot[0]-flux,offset)

    def test_blocks_preserve_integrations(self):
        mask = np.tile([[True,True,False],[False,True,False]],(40,1))
        with patch('inverse_select.observing',return_value=mask[None]):
            labels = fold_ids(np.zeros((80,8,3)))
        self.assertEqual(len(np.unique(labels)),FOLDS)
        self.assertTrue(np.all(np.diff(labels)>=0))
        self.assertTrue(np.all(labels[::3]==labels[1::3]))

    def test_missing_block(self):
        with self.assertRaises(ValueError):
            validation(np.zeros((4,2)),np.zeros(4,complex),FLUX_JY,np.zeros(4))

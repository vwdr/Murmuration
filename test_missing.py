import unittest
import numpy as np
from inverse_bench import ENTROPY_PER_JY
from missing_entropy import METRIC, RESTORE, information, posterior
from missing_burns import risk
from missing_modes import ambiguous, NULL_TOL_JY
from reliability import FLUX_JY
from unittest.mock import patch

TOL = 1e-10


class MissingTest(unittest.TestCase):
    def test_entropy_curvature(self):
        rng = np.random.default_rng(314)
        flux = rng.uniform(.01,1,len(METRIC))
        flux *= FLUX_JY/flux.sum()
        design = rng.normal(size=(80,len(flux)))+1j*rng.normal(size=(80,len(flux)))
        gram = information(design)
        inverse = posterior(gram,flux)
        hessian = gram+np.diag(ENTROPY_PER_JY/flux)
        np.testing.assert_allclose(inverse@hessian,np.eye(len(flux)),atol=TOL,rtol=0)
        variance = np.mean(np.sum((RESTORE@inverse)*RESTORE,axis=1))*1e12
        np.testing.assert_allclose(risk(gram,flux),variance,rtol=TOL)
        self.assertLess(risk(gram*2,flux),risk(gram,flux))

    def test_indistinguishable_flux(self):
        rng = np.random.default_rng(818)
        axes = np.exp(1j*rng.normal(size=(2,12,224)))
        with patch('missing_modes.responses',return_value=[(np.ones(12),axes)]):
            a,b = ambiguous(0,'test')
        for image in (a,b):
            self.assertGreaterEqual(image.min(),0)
            self.assertAlmostEqual(image.sum(),FLUX_JY)
        self.assertAlmostEqual(abs(a-b).sum(),2*FLUX_JY)
        self.assertLess(abs(((axes[1]@(a-b))*axes[0]).sum(1)).max(),NULL_TOL_JY)

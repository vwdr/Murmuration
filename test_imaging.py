import unittest
import numpy as np
from imaging_audit import PILOT,HELD,coverage,observations,DRAWS
from imaging_controls import interior
from imaging_solver import design,solve,operator
from planning_images import reconstruct
from imaging_floor import projection
import instrument as I


class ImagingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(337)
        self.mid = rng.uniform(100,700,(100,2))
        self.samples = self.mid+np.array([-1.,0.,1.])[:,None,None]*rng.normal(size=(100,2))

    def test_support_and_exposure(self):
        self.assertFalse(set(PILOT)&set(HELD))
        radius = np.linalg.norm(self.mid,axis=-1)
        rotated = coverage(self.samples,'angle',2)
        np.testing.assert_allclose(np.linalg.norm(rotated[1],axis=-1),radius)
        radial = coverage(self.samples,'radius',2)
        bounded = interior(self.samples,radial)
        for path in (radial,rotated,bounded):
            np.testing.assert_allclose(path[2]-path[0],self.samples[2]-self.samples[0],atol=1e-10)
        lengths = np.linalg.norm(bounded[1],axis=-1)
        self.assertTrue(((lengths>=radius.min())&(lengths<=radius.max())).all())
        np.testing.assert_allclose(bounded[1]/lengths[:,None],self.mid/radius[:,None])

    def test_paired_instrument_factors(self):
        signal = np.array([.1,.04j])
        gain = np.array([.95,.9])
        phase = np.full((DRAWS,2),1j)
        thermal = np.full_like(phase,.002)
        obs = dict(observations(signal,gain,phase,thermal))
        np.testing.assert_allclose(obs['ideal'][0],signal)
        np.testing.assert_allclose(obs['clean'][0],gain*signal)
        np.testing.assert_allclose(obs['phase'],phase*gain*signal)
        np.testing.assert_allclose(obs['thermal']-obs['clean'],thermal)
        np.testing.assert_allclose(obs['full']-obs['phase'],thermal)

    def test_stationary_design_and_legacy_agreement(self):
        uv = self.mid/I.WAVE
        matrix = design(np.stack([self.mid]*3),np.ones(len(uv)),True)
        np.testing.assert_allclose(matrix,operator(uv),atol=1e-12)
        vis = matrix[:,14]*.15
        np.testing.assert_allclose(next(solve(matrix,vis[None],'legacy')),reconstruct(uv,vis),atol=1e-10)
        with self.assertRaises(ArithmeticError):
            next(solve(matrix,np.zeros_like(vis[None]),'legacy'))

    def test_projection_is_positive_unit_norm(self):
        for target in (0,1):
            flux,image,error = projection(target)
            self.assertTrue((flux>=0).all())
            self.assertAlmostEqual(np.linalg.norm(image),1.)
            self.assertLess(error,.15)

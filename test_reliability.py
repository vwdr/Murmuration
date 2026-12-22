import unittest
import numpy as np
from scipy.special import jn_zeros
import dynamics as D
import instrument as I
from reliability import sky, TARGETS, station_errors, FLUX_JY
from reliability_transfer import TRAIN, TEST
from scale_clean import geometry, deconvolve, restoration
from inverse_bench import clean

UV_RADIUS_M = 450.
N_ANGLES = 128
TOL_JY = 1e-12


class ReliabilityTest(unittest.TestCase):
    def test_skies(self):
        for target in TARGETS:
            image = sky(target)
            self.assertGreaterEqual(image.min(),0.)
            self.assertAlmostEqual(image.sum(),FLUX_JY)
            self.assertFalse(np.allclose(image,image[::-1,::-1]))
        self.assertFalse(set(TRAIN)&set(TEST))

    def test_phase_closure(self):
        rng = np.random.default_rng(44)
        for drift in (False,True):
            gain = station_errors(rng.normal(size=(100,D.N,2)),drift)
            lookup = dict(zip(zip(D.I,D.J),gain.T))
            triangle = lookup[0,1]*lookup[1,2]*lookup[0,2].conj()
            np.testing.assert_allclose(np.angle(triangle),0,atol=1e-13)
            if not drift:
                np.testing.assert_allclose(abs(gain),1,atol=1e-13)

    def test_radial_null(self):
        theta = np.arange(N_ANGLES)*2*np.pi/N_ANGLES
        uv = np.column_stack([np.cos(theta),np.sin(theta)])*UV_RADIUS_M/I.WAVE
        beam,ratio,radius = restoration(uv)
        expected = jn_zeros(0,1)[0]*I.WAVE/(2*np.pi*I.DX*UV_RADIUS_M)
        self.assertAlmostEqual(radius,expected,places=8)
        self.assertAlmostEqual(beam.max(),1.)
        self.assertGreater(ratio,0.)

    def test_point_limit(self):
        rng = np.random.default_rng(95)
        uv = rng.normal(size=(128,2))*UV_RADIUS_M/I.WAVE
        vis = FLUX_JY*np.exp(-2j*np.pi*I.DX*(uv@np.array([5,-8])))
        reference,count = clean(uv,vis,I.SIGMA,FLUX_JY)
        image,counts,_ = deconvolve(geometry(uv),vis,FLUX_JY,(0.,))
        self.assertEqual(counts[0],count)
        np.testing.assert_allclose(image,reference,atol=TOL_JY,rtol=0)

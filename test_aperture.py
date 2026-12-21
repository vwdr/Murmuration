import unittest
import numpy as np
import dynamics as D
import local_flock as L
from aperture import coverage, features, optimize
from aperture_study import CUT, TRAIN, TEST
from aperture_choice import CONFIRM
from stk_compare import coast,compare


class ApertureTests(unittest.TestCase):
    def test_conjugacy_and_complementarity(self):
        repeated = np.array([[[140.,0.,0.],[-140.,0.,0.]]])
        crossed = np.array([[[140.,0.,0.],[0.,140.,0.]]])
        radial,score = coverage(repeated,True,0)
        np.testing.assert_allclose(coverage(-crossed,True,0),coverage(crossed,True,0))
        np.testing.assert_allclose(radial,coverage(crossed,True,0)[0])
        self.assertGreater(coverage(crossed,True,0)[1][0],score[0])

    def test_unheard_motion_is_invisible(self):
        orbit = D.initial([91312])
        relative,heard = D.edges(orbit)
        heard[...,0] = False
        options = L.actions(relative,heard)[...,1:11,:]
        flock = np.zeros(options.shape[:-1])
        args = (heard,orbit[...,6],options,flock,0)
        before = features(CUT,relative,*args)
        relative[...,0,:] += 500.
        np.testing.assert_array_equal(before,features(CUT,relative,*args))

    def test_joint_end_of_flight(self):
        orbit = D.initial([91312,91313])
        relative,heard = D.edges(orbit)
        options = L.actions(relative,heard)[...,1:11,:]
        for step in (CUT,D.STEPS-L.STRIDE):
            picks = optimize(step,orbit,options,np.zeros(options.shape[:-1]),[0,1],
                             np.random.default_rng(1))
            self.assertEqual(picks.shape,(2,D.N))
            self.assertTrue(((picks>=0)&(picks<10)).all())

    def test_disjoint_releases(self):
        starts = np.concatenate([TRAIN,TEST,CONFIRM])
        self.assertEqual(len(starts),len(set(starts)))

    def test_external_epoch_units_and_missing_samples(self):
        reference = coast(0.)
        with self.assertRaises(ValueError):
            compare(reference,reference[:-1])
        shifted = reference.copy()
        shifted[:,0] += 1.
        with self.assertRaises(ValueError):
            compare(reference,shifted)
        wrong_scale = reference.copy()
        wrong_scale[:,1:] /= 1000
        with self.assertRaises(ArithmeticError):
            compare(reference,wrong_scale)

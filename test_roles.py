import unittest
import numpy as np
from mixed_roles import (TRAIN,TEST,D,context,fit,prepare,flight,SURVEY_ARCSEC,SURVEY_WIDTH,
                         measure)
from aperture_study import fly,ROOT


class RoleTests(unittest.TestCase):
    def test_context_symmetry_and_packet_loss(self):
        rng = np.random.default_rng(56)
        relative = rng.normal(size=(2,D.N,D.K,6))
        heard = rng.random(relative.shape[:-1])>.3
        heard[:,0] = False
        cues = context(relative,heard)
        relative[~heard] = 1e6
        for axis in (0,3):
            relative[...,axis:axis+2] = relative[...,axis:axis+2]@np.array([[0.,1.],[-1.,0.]])
        np.testing.assert_allclose(cues,context(relative[:,:,::-1],heard[:,:,::-1]),atol=1e-12)
        self.assertFalse(cues[:,0].any())

    def test_constant_reward(self):
        cues = np.random.default_rng(6).normal(size=(5,D.N,6))
        _,_,bias,slopes = fit(cues,np.full((5,D.N,2),-.25))
        np.testing.assert_array_equal(bias,[-.25,-.25])
        self.assertFalse(slopes.any())
        self.assertFalse(set(TRAIN)&set(TEST))

    def test_shared_role_reproduces_frozen_policy(self):
        seeds = [99012,99013]
        batch = prepare(seeds,SURVEY_ARCSEC,False,SURVEY_WIDTH)
        roles = np.broadcast_to(np.arange(2)[:,None],(2,D.N))
        paths,commands,gains,_ = flight(batch,seeds,roles)
        scores,_,original = fly(batch,seeds,['00','11'],'reward',np.load(ROOT/'weights.npz')['reward'])
        np.testing.assert_array_equal(paths,original[0])
        for j,seed in enumerate(seeds):
            args = paths[j],commands[j],gains[j],seed,j
            error = measure(*args,1)[0]
            self.assertAlmostEqual(error,scores[j][1]['error'],places=10)
            self.assertAlmostEqual(measure(*args,2)[0],
                                   (error+measure(*args,1,first_draw=1)[0])/2,places=10)

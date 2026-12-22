import unittest
import numpy as np
import dynamics as D
import instrument as I
from adaptive import packets,CUT
from pair_credit import contrasts,permute_power,survey_batch,SCALE_WAVELENGTHS


class PairTests(unittest.TestCase):
    def test_packet_identity(self):
        seeds = [110011]
        orbit,commands = survey_batch(seeds,0)[:2]
        vis = np.broadcast_to(np.arange(len(D.I)),(1,CUT,len(D.I)))
        args = orbit,commands,seeds,vis
        baseline,local,valid,ids = packets(*args,with_pairs=True)
        for old,new in zip(packets(*args),(baseline,local,valid),strict=True):
            np.testing.assert_array_equal(old,new)
        np.testing.assert_array_equal(ids[valid],local[valid])
        self.assertTrue((ids[~valid]==-1).all())
        receiver = np.broadcast_to(np.arange(D.N)[None,:,None,None],ids.shape)[valid]
        self.assertTrue(((D.I[ids[valid]]==receiver)|(D.J[ids[valid]]==receiver)).all())

    def test_scramble_preserves_local_exposures(self):
        power = np.arange(24.).reshape(1,2,4,3)
        valid = power%5!=0
        swapped = permute_power(power,valid,[99])
        np.testing.assert_array_equal(np.sort(swapped,-1),np.sort(power,-1))
        np.testing.assert_array_equal(swapped[~valid],power[~valid])
        self.assertTrue((swapped[valid]!=power[valid]).all())

    def test_weighted_axial_covariance(self):
        # Two pairs with equal thermal variance and orthogonal projected baselines.
        baseline = np.array([[[1.,0.,0.],[0.,2.,0.]],[[0.,2.,0.],[1.,0.,0.]]])*I.WAVE*SCALE_WAVELENGTHS
        ids = np.array([[0,1],[1,0]])
        power = np.where(ids==0,-I.SIGMA**2,0.)
        expected = I.SIGMA**2*np.array([.25,-.5,0.])
        for sign in (1,-1):
            np.testing.assert_allclose(contrasts(sign*baseline,power,ids),expected,atol=1e-14)
        np.testing.assert_array_equal(contrasts(baseline,power,np.full_like(ids,-1)),np.zeros(3))

    def test_identical_noise_copies_preserve_ridge_penalty(self):
        from mixed_roles import fit
        from pair_repeat import augmented_fit
        rng = np.random.default_rng(22)
        cues = rng.normal(size=(9,D.N,6))
        reward = rng.normal(size=(9,D.N))
        expected = fit(cues,reward[...,None])
        repeated = augmented_fit(np.repeat(cues[None],8,axis=0),reward)
        for before,after in zip(expected,repeated,strict=True):
            np.testing.assert_allclose(before,after,rtol=0,atol=1e-12)

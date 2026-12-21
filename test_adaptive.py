import unittest
import numpy as np
from adaptive import CUT, BANK, branch, packets, infer_local, measurements, update
from adaptive_study import GRID, WIDTHS, evaluate
from local_flock import fly, ensemble
from local_study import D, observing
from radius import predict, coords


class Adaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds = [72001]
        cls.h,cls.u,_ = fly('fixed_ensemble',cls.seeds)
        cls.vis = measurements(cls.h,cls.seeds,.731,1.35)

    def test_held_data_is_invisible(self):
        w,_ = update(self.h,self.u,self.seeds,self.vis)
        wrong = self.vis.copy()
        wrong[:,CUT:] = complex(np.nan,np.nan)
        other,_ = update(self.h,self.u,self.seeds,wrong)
        np.testing.assert_array_equal(w,other)
        with self.assertRaises(ValueError):
            packets(self.h,self.u,self.seeds,self.vis)

    def test_other_pairs_cannot_affect_m01(self):
        wrong = self.vis.copy()
        wrong[...,D.I!=0] = 10+5j
        w,_ = update(self.h,self.u,self.seeds,self.vis)
        other,_ = update(self.h,self.u,self.seeds,wrong)
        np.testing.assert_array_equal(w[:,0],other[:,0])
        self.assertGreater(abs(w-other).max(),.01)

    def test_no_accepted_measurements(self):
        b = np.zeros((1,8,32,3,3))
        ok = np.zeros(b.shape[:-1],bool)
        weights = infer_local(b,np.ones_like(ok)*10j,ok)
        np.testing.assert_allclose(weights,.1)
        r = np.ones((1,8,11,3,3,3))*300
        np.testing.assert_allclose(ensemble(r,weights),ensemble(r))

    def test_local_signal(self):
        b = np.random.default_rng(321).normal(size=(1,8,32,3,3))*300
        z = 2*predict(BANK[4][0],coords(b),BANK[4][1])
        w = infer_local(b,z,np.ones_like(z,bool))
        np.testing.assert_array_equal(w.argmax(-1),4)

    def test_local_mask(self):
        u = self.u[:,:CUT].copy()
        u[:,1,0] = [1,0,0]
        _,_,ok = packets(self.h[:,:CUT+1],u,self.seeds,self.vis[:,:CUT])
        self.assertFalse(ok[:,0,1].any())
        self.assertFalse(ok[:,:,::4].any())
        self.assertTrue((ok.sum(-1)<=3).all())
        np.testing.assert_array_equal(observing(self.u[:,:CUT]),observing(self.u)[:,:CUT])
        self.assertEqual(int((observing(u)!=observing(self.u)[:,:CUT]).sum()),7)

    def test_causal_branch(self):
        h,u,w,c = branch(self.h,self.u,self.seeds,self.vis)
        self.assertTrue((c<=72).all())
        np.testing.assert_allclose(w.sum(-1),1.)
        np.testing.assert_array_equal(h[:,:CUT+1],self.h[:,:CUT+1])
        self.assertTrue((u[:,CUT:]!=self.u[:,CUT:]).any())

    def test_radius_width_recovery(self):
        scores = 25-((GRID[None,:]-.731)/.01)**2-((WIDTHS[:,None]-1.35)/.1)**2
        result = evaluate(scores[None])
        self.assertAlmostEqual(result['radius_as'][0],.731)
        self.assertAlmostEqual(result['width_fit'][0],1.35)
        self.assertFalse(result['flag'][0])

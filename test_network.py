import unittest
import numpy as np
from network import Tracker,share,neighbors
from network_flight import prepare,fly,CUT,D
from pointing import advance,WN,INERTIA,pair_gains
from orbit_check import independent


class LinkTests(unittest.TestCase):
    def test_identity_survives_reordering(self):
        t = Tracker(1)
        ids = np.tile(np.arange(3),(1,8,1))
        seen = np.ones_like(ids,bool)
        t.update(ids,seen,seen)
        prior = seen.copy()
        prior[...,0] = False
        t.update(ids,seen,prior)
        p = t.update(ids[...,::-1],seen,seen)
        self.assertTrue((p[...,0,0]>p[...,0,2]).all())

    def test_share_excludes_return_and_duplicates(self):
        ids = np.tile(np.array([7,2,1]),(1,8,1))
        heard = np.zeros_like(ids,bool)
        heard[0,0,:] = True
        peer = np.zeros_like(ids)
        peer[0,1,0] = 7
        peer[0,7,0] = 1
        valid = np.zeros_like(heard)
        valid[0,[1,2,7],0] = True
        b = np.ones((*ids.shape,3))*90
        f,n = share([(b,peer,valid,np.ones_like(ids))],ids,heard,np.zeros((1,8),int))
        self.assertEqual(n.sum(),1)
        self.assertGreater(f[0,0,0,0],0)
        self.assertFalse(f[:,1:].any())

    def test_zero_observation_on_missing_link(self):
        y = D.initial([87030])
        ids,eligible,ok,rel = neighbors(y,np.zeros((1,D.N,D.N),bool))
        self.assertTrue(eligible.any())
        self.assertFalse(ok.any())
        self.assertFalse(rel.any())

    def test_outage_coast_and_causality(self):
        a = prepare([87031],.547,False,.85)
        first = fly(a,'collective')
        b = tuple(x.copy() for x in a)
        b[5][:,CUT+1:] = False
        second = fly(b,'collective')
        np.testing.assert_array_equal(first['u'][:,:CUT+1],second['u'][:,:CUT+1])
        self.assertFalse(second['u'][:,CUT+1:].any())
        self.assertEqual(second['shared'][0],0)
        self.assertTrue((first['gains']<=1.).all())

    def test_steady_pointing_error(self):
        state = np.zeros((1,8,3,2))
        cmd = np.zeros((1,8,3))
        _,v,_ = advance(state,cmd,cmd)
        np.testing.assert_allclose(pair_gains(v),1.)
        force = np.ones_like(cmd)*1e-6
        for _ in range(20):
            state,v,_ = advance(state,cmd,force)
        np.testing.assert_allclose(state[...,0],force/INERTIA/WN**2)
        self.assertTrue((pair_gains(v)<1.).all())

    def test_dop853_burn(self):
        y = D.initial([87035])
        cmd = np.full((1,8,3),.1)
        check = independent(y,cmd[:,None])
        np.testing.assert_allclose(check[:,1],D.propagate(y,cmd),rtol=0,atol=1e-5)

    def test_pool_stays_with_receiver(self):
        tracker = Tracker(1,pooled=True)
        ids = np.tile(np.arange(3),(1,8,1))
        valid = np.ones_like(ids,bool)
        tracker.update(ids,valid,valid)
        next_state = valid.copy()
        next_state[:,0,0] = False
        p = tracker.update(ids,valid,next_state)
        self.assertAlmostEqual(p[0,0,0,1],3/5)
        self.assertAlmostEqual(p[0,1,0,1],4/5)

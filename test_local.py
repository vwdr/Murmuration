import unittest
import numpy as np
import dynamics as D
import local_flock as L
from local_study import observing, audit


class LocalPolicy(unittest.TestCase):
    def test_self_count(self):
        self.assertAlmostEqual(L.bird(1,1.),1.1)
        self.assertAlmostEqual(L.bird(3,.5),.6-.9+1.5-np.log(3))

    def test_shared_and_order_independent(self):
        y = D.initial([70000])
        r,ok = D.edges(y)
        for mode in ('flock','science','fixed_ensemble'):
            u,_ = L.decide(r,ok,y[...,6],mode,7200)
            for i in range(D.N):
                a,_ = L.decide(r[0,i,::-1],ok[0,i,::-1],y[0,i,6],mode,7200)
                np.testing.assert_allclose(a,u[0,i])

    def test_ignored_packets(self):
        r,ok = D.edges(D.initial([70001]))
        ok[...,2] = False
        a = L.decide(r,ok,np.full((1,8),150.),'science',3600)[0]
        r[...,2,:] = 0
        b = L.decide(r,ok,np.full((1,8),150.),'science',3600)[0]
        np.testing.assert_allclose(a,b)

    def test_symmetry(self):
        b = D.baselines(D.initial([71000]))
        np.testing.assert_allclose(L.response(b),L.response(-b))
        np.testing.assert_allclose(L.ensemble(b),L.ensemble(-b),atol=1e-10)

    def test_emergency_and_budget(self):
        for mode in ('fixed_ensemble','fixed_flock'):
            h,u,_ = L.fly(mode,[68000,71000])
            self.assertGreater(audit(h,u).min(),100)
            self.assertLessEqual(D.norm(u).max(),1+1e-12)
            np.testing.assert_allclose(D.MASS-h[:,-1,:,6],L.BUDGET,atol=1e-10)
            mask = observing(u)
            self.assertLess(mask[0].sum(),1680)
            self.assertFalse(mask[:,::4].any())

    def test_one_station_interrupt(self):
        u = np.zeros((1,80,8,3))
        u[0,2,4,0] = 1.
        mask = observing(u)
        np.testing.assert_array_equal(mask[0,2],(D.I!=4)&(D.J!=4))
        self.assertEqual(mask.sum(),1680-7)


if __name__=='__main__':
    unittest.main()

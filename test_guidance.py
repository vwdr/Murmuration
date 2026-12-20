import unittest
import tempfile
from pathlib import Path
import numpy as np
import guidance as G
import dynamics as D
from contingency import delayed_loss
from correlator import average, windows
from ephemeris import export


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        self.y = D.initial([62002])[0]
        self.u = D.limit(np.random.default_rng(32).normal(size=(D.N,3)))
        self.h = np.stack([self.y,D.propagate(self.y,self.u)])
        self.h = np.concatenate([self.h,D.propagate(self.h[-1],-self.u)[None]])

    def test_hill_unforced(self):
        # Exact normal oscillator and constant along-track offset.
        y = G.transition(np.pi/G.N0/2)@np.array([0.,7.,3.,0.,0.,0.,0.,0.,0.])
        np.testing.assert_allclose(y[:6],[0,7,0,0,0,-3*G.N0],atol=1e-12)

    def test_held_burn(self):
        basis = G.frame(self.y)
        a,b = G.predictor(1800)
        acc = self.u@basis.T*D.THRUST/D.MASS
        local = a[0]@G.relative(self.y,basis).T+b[0]@(acc[D.I]-acc[D.J]).T
        actual = G.relative(self.h[1],G.frame(self.h[1]))[:,:3]
        np.testing.assert_allclose(local.T,actual,atol=.005,rtol=0)

    def test_guard_slack(self):
        y = self.y.copy()
        y[0] = y[1]
        y[0,0] += 70
        u,changed,slack = G.protect(y,self.u)
        self.assertTrue(changed)
        self.assertGreater(slack,50)
        self.assertLessEqual(D.norm(u).max(),1+1e-12)

    def test_unilateral(self):
        for delay in (0,90):
            bounds = delayed_loss(self.h[None],delay,180,15)[0]
            for k,y in enumerate(self.h[1:]):
                u = np.zeros_like(self.u)
                if delay and k==0:
                    u = -self.u.copy()
                    u[2] = 0
                gap = np.inf
                for t in range(181):
                    gap = min(gap,np.linalg.norm(D.baselines(y),axis=-1).min())
                    y = D.propagate(y,u if t<90 else u*0,1)
                self.assertAlmostEqual(bounds[k,2],gap,delta=.01)

    def test_integration(self):
        spline,t,_ = windows(self.h,90)
        v,l = average(spline,t,order=5)
        fine,m = average(spline,t,order=17)
        np.testing.assert_allclose(l,m,atol=1e-7)
        self.assertLess(np.linalg.norm(v-fine)/np.linalg.norm(fine),.002)
        with self.assertRaises(ValueError):
            windows(self.h,22)

    def test_ephemeris(self):
        with tempfile.TemporaryDirectory() as folder:
            export(self.h,folder)
            for i in range(D.N):
                lines = (Path(folder)/f'M{i+1:02}.e').read_text().splitlines()
                data = np.loadtxt(lines[lines.index('EphemerisTimePosVel')+1:-1])
                np.testing.assert_array_equal(data[:,0],[0,90,180])
                np.testing.assert_allclose(data[:,1:],self.h[:,i,:6],rtol=1e-15)

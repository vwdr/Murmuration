import unittest
import numpy as np
import torch
from scipy.integrate import solve_ivp
import dynamics as D
import instrument as inst
from learn import Actor, tensor


class Checks(unittest.TestCase):
    def test_kepler(self):
        a = np.array([D.R0,0,0,0,np.sqrt(D.MU/D.R0),0,D.MASS])
        y = a.copy()
        period = 2*np.pi*np.sqrt(D.R0**3/D.MU)
        for _ in range(1000):
            y = D.propagate(y,np.zeros(3),period/1000,j2=0.)
        err = np.linalg.norm(y[:3]-a[:3])
        print('Kepler one-revolution closure (m)',err)
        self.assertLess(err,.03)

    def test_reference(self):
        y = D.initial([30])[0,0]
        u = np.array([.4,.5,-.3])
        def rhs(t,s):
            x,y,z = s[:3]
            r = np.linalg.norm(s[:3])
            k = 1.5*D.MU*D.RE**2*D.J2/r**5
            perturb = k*((5*(z/r)**2-1)*s[:3]-[0,0,2*z])
            acc = -D.MU*s[:3]/r**3 + perturb + u*D.THRUST/s[-1]
            return np.r_[s[3:6],acc,-D.THRUST*np.linalg.norm(u)/D.VE]
        ref = solve_ivp(rhs,(0,D.DT*D.STEPS),y,method='DOP853',rtol=2e-13,atol=1e-11)
        self.assertTrue(ref.success)
        for _ in range(D.STEPS):
            y = D.propagate(y,u)
        err = np.linalg.norm(y[:3]-ref.y[:3,-1])
        print('DOP853 endpoint discrepancy (m)',err)
        self.assertLess(err,.003)

    def test_mass(self):
        y = D.initial([30])
        z = D.propagate(y,np.full_like(y[...,:3],10.))
        np.testing.assert_allclose(y[...,6]-z[...,6],D.DT*D.THRUST/D.VE,atol=1e-12)
        y[...,6] = D.DRY
        np.testing.assert_array_equal(D.propagate(y,y[...,:3]),D.propagate(y,0*y[...,:3]))

    def test_actor(self):
        actor = Actor()
        y = D.initial([2,5])
        x = tensor(y)
        self.assertEqual(tuple(x.shape),(2,D.N,D.K,7))
        self.assertEqual(tuple(actor(x).shape),(2,D.N,3))
        torch.testing.assert_close(actor(x),actor(x.flip(2)))
        torch.testing.assert_close(actor(x*0),torch.zeros(2,D.N,3))
        rotation = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        z = x.clone()
        for k in (0,3):
            z[...,k:k+3] = x[...,k:k+3]@rotation
        torch.testing.assert_close(actor(z),actor(x)@rotation)

    def test_crossing(self):
        y = D.initial([5])
        z = y.copy()
        z[:,[0,1]] = y[:,[1,0]]
        self.assertLess(D.closest(y,z)[0],1e-9)

    def test_optics(self):
        sky = inst.lens()
        self.assertAlmostEqual(sky.sum(),1.)
        uv = np.array([[[10.,40.],[20000.,300000.]]])
        beam = inst.dirty(uv,np.ones((1,2)))
        self.assertAlmostEqual(beam[inst.PIX//2,inst.PIX//2],1.)
        self.assertTrue(np.all(beam<=1+1e-12))
        h = np.repeat(D.initial([500]),2,axis=0)
        _,uv,v = inst.observe(h,8)
        g = np.random.default_rng(8)
        v -= inst.SIGMA*(g.normal(size=v.shape)+1j*g.normal(size=v.shape))
        coords = (np.arange(inst.PIX)-inst.PIX//2)*inst.DX
        x,y = np.meshgrid(coords,coords)
        exact = np.array([(sky*np.exp(-2j*np.pi*(a*x+b*y))).sum() for a,b in uv[0]])
        print('Maximum visibility discrepancy (Jy)',np.max(abs(v[0]-exact)))
        self.assertLess(np.max(abs(v[0]-exact)),.005)


if __name__=='__main__':
    unittest.main(verbosity=2)

import unittest
import numpy as np
from radius import predict, coords
from fisher import PRIOR, FLUX, jacobian, precision, information, forecast, BANK, I
from fisher_flight import flight, survey, L, CUT, D, Memory


class FisherChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds = range(83200,83203)
        cls.batch = survey(cls.seeds, .61)

    def test_derivatives_match_visibility_model(self):
        b = np.array([[[[300., -110., 35.], [15., 200., -1.]]]])
        for index in (0, 7, 9):
            r, w = BANK[index]
            q = coords(b)
            j = jacobian(b, np.array([[index]]))
            ref = [FLUX*(predict(r+.001,q,w)-predict(r-.001,q,w))/.002,
                   predict(r,q,w), FLUX*(predict(r,q,w+.01)-predict(r,q,w-.01))/.02]
            np.testing.assert_allclose(j, np.stack(ref,-1), rtol=1e-5, atol=2e-7)

    def test_information_and_schur_complement(self):
        rng = np.random.default_rng(99)
        j = rng.normal(size=(4,8,3))+1j*rng.normal(size=(4,8,3))
        a = np.concatenate([j.real,j.imag],1)
        f = PRIOR+information(j,np.ones((4,8),bool))
        np.testing.assert_allclose(f, PRIOR+a.swapaxes(-1,-2)@a/I.SIGMA**2)
        np.testing.assert_allclose(precision(f), 1/np.linalg.inv(f)[:,0,0])
        self.assertTrue((precision(f)<=f[:,0,0]).all())

    def test_known_nuisance_and_no_signal(self):
        j = np.array([[1.+0j, 1., 0.]])
        f = PRIOR+information(j,np.array([True]))
        self.assertLess(precision(f), f[0,0])
        np.testing.assert_array_equal(PRIOR+information(j,np.array([False])),PRIOR)

    def test_locality_and_nonnegative_gain(self):
        h, _, w, f, *_ = self.batch
        y = h[:, -1]
        rel, ok = D.edges(y)
        def gain():
            return forecast(rel, ok, y[...,6], L.actions(rel,ok)[...,1:11,:],w.argmax(-1),f)[0]
        initial = gain()
        self.assertGreaterEqual(initial.min(), -1e-11)
        rel[:,1:] *= .1
        np.testing.assert_array_equal(initial[:,0], gain()[:,0])
        ok[:] = False
        np.testing.assert_allclose(gain(),0.,atol=1e-10)

    def test_original_flights_match(self):
        for mode in ('raw','memory'):
            memory = Memory(len(self.seeds),'online') if mode=='memory' else None
            h,u,_ = L.fly('fixed_ensemble', self.seeds, update_at=CUT,
                          weights=self.batch[2],memory=memory)
            actual, commands, *_ = flight(self.batch,mode)
            np.testing.assert_array_equal(actual,h)
            np.testing.assert_array_equal(commands,u)

    def test_full_blackout_cannot_create_information(self):
        _, _, _, trace, *_ = flight(self.batch,'fisher',loss=1.)
        np.testing.assert_allclose(trace[...,0],trace[...,1])
        np.testing.assert_allclose(trace[...,0],trace[...,2])

    def test_future_packets_do_not_change_first_decision(self):
        batch = tuple(a.copy() for a in self.batch)
        batch[4][:,CUT+1:] *= 10.
        batch[5][:,CUT+1:] = 0.
        ref = flight(self.batch,'fisher',loss=.25)[1]
        other = flight(batch,'fisher',loss=.25)[1]
        np.testing.assert_array_equal(ref[:,:CUT+1],other[:,:CUT+1])

import unittest
import numpy as np
import dynamics as D
from fourier_memory import Memory, CELL, coverage, route
from adaptive import CUT, packets, fly
from memory_study import sky_frame


class FourierTests(unittest.TestCase):
    def test_sign_and_station_isolation(self):
        m = Memory(2, 'online')
        b = np.zeros((2, D.N, D.K, 3))
        b[..., 0] = CELL*4
        ok = np.zeros(b.shape[:-1], bool)
        ok[0, 3, 0] = True
        m.add(b, ok)
        proposal = b[:, :, None, None]
        expected = np.ones(proposal.shape[:-1])
        expected[0, 3] = .75
        np.testing.assert_allclose(m.discount(-proposal), expected)
        np.testing.assert_allclose(m.discount(proposal), expected)
        self.assertEqual(coverage(np.array([[0, CELL], [0, -CELL], [CELL, 0]])), 2)

    def test_no_missing_or_burning_pairs(self):
        p = np.zeros((1, D.N, 3))
        p[0, :, 0] = np.arange(D.N)*2000
        p[0, 1, 0] = CELL
        u = np.zeros_like(p)
        _, ok = route(p, p, u)
        self.assertEqual(ok.sum(), 2)
        u[0, 0, 1] = .75
        self.assertFalse(route(p, p, u)[1].any())

    def test_frozen_matches_completed_packets(self):
        seeds = [81000, 81001]
        h, u, _ = fly('fixed_ensemble', seeds)
        b, _, ok = packets(h[:, :CUT+1], u[:, :CUT], seeds,
                           np.zeros((2, CUT, len(D.I))))
        ref = Memory(2, 'online')
        for k in range(CUT):
            ref.add(b[:, :, k], ok[:, :, k])
        actual = Memory(2, 'frozen')
        fly('fixed_ensemble', seeds, update_at=CUT,
            weights=np.full((2, D.N, 10), .1), memory=actual)
        np.testing.assert_allclose(actual.count, ref.count, atol=2e-6)

    def test_rotated_sky_and_control(self):
        h = D.initial([81004])
        original = h.copy()
        rotated = sky_frame(h, True)
        np.testing.assert_array_equal(h, original)
        np.testing.assert_allclose(D.baselines(rotated)[..., :2],
                                   D.baselines(h)[..., 1::-1]*[1, -1])
        b = np.zeros((1, D.N, 1, 3))
        b[..., 0] = CELL*2
        m = Memory(1, 'rotated')
        m.add(b, np.ones(b.shape[:-1], bool))
        np.testing.assert_allclose(m.discount(b[:, :, None, None]), 1.)
        np.testing.assert_allclose(m.discount(b[..., [1, 0, 2]][:, :, None, None]), .75)

    def test_real_nuisance_projection(self):
        from memory_diagnostics import residual_norm
        signal = np.array([[1.+0j, 0.]])
        size = np.array([[0., 1.j]])
        combined = 2*signal-3*size
        np.testing.assert_allclose(residual_norm(signal, size, combined), 0., atol=1e-12)
        np.testing.assert_allclose(residual_norm(signal, size, combined+1j*signal), 1.)

import unittest
import torch
import numpy as np
from flock_learning import Actor, prepare, rollout, temper, L, CUT


class LearningTests(unittest.TestCase):
    def test_temper(self):
        uncertain = np.tile([.2, 0.], 5)
        sharp = np.eye(10)[3]
        np.testing.assert_allclose(temper(np.stack([uncertain, sharp])),
                                   [np.full(10, .1), sharp])

    def test_actor_is_local_and_neighbor_order_invariant(self):
        actor = Actor()
        x = torch.randn(2, 8, 10, 3, 5)
        before = actor(x)
        torch.testing.assert_close(actor(x.flip(-2)), before)
        x[:, 1:] = 0
        torch.testing.assert_close(actor(x)[:, 0], before[:, 0])
        torch.testing.assert_close(actor(x)[:, 1:], torch.zeros_like(before[:, 1:]))

    def test_exact_analytic_replay(self):
        seeds = range(78000, 78002)
        batch = prepare(seeds)
        for mode, weights in [('static', None), ('raw', batch[2]), ('tempered', temper(batch[2]))]:
            h, u, *_ = rollout(batch, mode)
            ref, cmd, _ = L.fly('fixed_ensemble', seeds, update_at=CUT, weights=weights)
            np.testing.assert_array_equal(h, ref)
            np.testing.assert_array_equal(u, cmd)

    def test_learned_commands_follow_budget(self):
        batch = prepare(range(78003, 78006))
        h, u, *_ = rollout(batch, actor=Actor())
        np.testing.assert_array_equal(h[:, :CUT+1], batch[0])
        np.testing.assert_array_equal(u[:, :CUT], batch[1])
        self.assertLessEqual((150-h[:, -1, :, 6]).max(), L.BUDGET+1e-10)

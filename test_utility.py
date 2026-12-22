import unittest
import numpy as np
import dynamics as D
from utility_floor import withdraw
from utility_local import tables, local_matrix, COUNT
from utility_game import replies, settle, COAST, FULL, payoffs, diagnostics


class UtilityTest(unittest.TestCase):
    def test_directed_replies(self):
        rng = np.random.default_rng(59)
        edges = rng.normal(size=(D.N,D.N,COUNT,COUNT))
        edges[np.arange(D.N),np.arange(D.N)] = 0
        cost = rng.random((D.N,COUNT))
        profile = rng.integers(COUNT,size=D.N)
        expected = np.stack([sum(edges[i,j,:,profile[j]] for j in range(D.N))-cost[i]
                             for i in range(D.N)])
        np.testing.assert_allclose(replies(edges,cost,profile),expected)

    def test_cycle(self):
        edges = np.zeros((D.N,D.N,COUNT,COUNT))
        edges[0,1,1,0] = edges[1,0,1,0] = 1.
        edges[0,1,0,1] = edges[1,0,0,1] = 1.
        cost = np.zeros((D.N,COUNT))
        self.assertEqual(settle(edges,cost)[2],'cycle')
        profile,_,status = settle(edges,cost,True)
        self.assertEqual(status,'fixed')
        self.assertEqual(diagnostics(edges,cost,profile)['regret_nat'],0.)

    def test_unheard_visibility(self):
        rng = np.random.default_rng(180)
        seen = np.zeros((D.N,4),bool)
        seen[0,:2] = True
        future = local_matrix(rng.normal(size=(2,COUNT,COUNT,4,2))*200)
        matrix = local_matrix(rng.normal(size=(4,2))*200)
        packet = (matrix,seen,[(0,1,future,np.zeros((COUNT,COUNT)),np.zeros((COUNT,COUNT)))],np.zeros((D.N,COUNT)))
        vis = np.full(4,.02+.01j)
        original = tables(packet,vis,.15)[0]
        vis[2:] = np.nan
        np.testing.assert_array_equal(original,tables(packet,vis,.15)[0])
        with self.assertRaises(ValueError):
            tables(packet,np.r_[vis,0j],.15)

    def test_fuel_margin(self):
        scores = np.zeros((3,D.N,D.N,COUNT,COUNT))
        dv = np.zeros((D.N,COUNT))
        dv[:,1:] = .005
        scores[0,0,1,1,:] = .019
        profile,_,_ = settle(*payoffs(scores,dv,FULL))
        np.testing.assert_array_equal(profile,COAST)
        scores[0,0,1,1,:] = .021
        self.assertEqual(settle(*payoffs(scores,dv,FULL))[0][0],1)

    def test_redundancy_alone_cannot_clear_floor(self):
        scores = np.zeros((3,D.N,D.N,COUNT,COUNT))
        scores[2,0,1,0,:] = 1.
        edges,cost = payoffs(scores,np.zeros((D.N,COUNT)),FULL)
        proposed = settle(edges,cost,True)[0]
        self.assertNotEqual(proposed[0],0)
        approved,_ = withdraw(edges,cost,scores[0],proposed)
        np.testing.assert_array_equal(approved,COAST)

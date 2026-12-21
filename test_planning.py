import unittest
from itertools import product
import numpy as np
import dynamics as D
import local_flock as L
from burn_planning import EXPOSURE_SEC, GAIN_SCALE, global_plan, local_plan, SCIENCE_WEIGHT
from fisher import PRIOR, forecast, jacobian, information, precision
from rigid_flight import initialize, advance, rotate
from planning_checks import encounter
from compact_study import deployment, PLANAR_SCALE
from planning_images import reconstruct, restored


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.orbit = D.initial([91917])
        self.relative,self.heard = D.edges(self.orbit)
        self.options = L.actions(self.relative,self.heard)[...,1:11,:]
        self.model = np.zeros((1,D.N),int)
        self.history = np.tile(PRIOR,(1,D.N,1,1))
        self.flock = L.utility(self.relative,self.heard,self.options,self.orbit[...,6],'flock',720.)

    def test_one_burn_matches_existing_fisher(self):
        args = (self.relative,self.heard,self.orbit[...,6],self.options,self.model,self.history)
        gain = forecast(*args)[0]
        np.testing.assert_array_equal(local_plan(*args,self.flock,False),
                                      (self.flock+SCIENCE_WEIGHT*gain).argmax(-1))

    def test_other_agents_cannot_affect_local_decision(self):
        def choose():
            return local_plan(self.relative,self.heard,self.orbit[...,6],self.options,
                              self.model,self.history,self.flock,True)
        initial = choose()
        self.relative[:,1:] *= .2
        self.model[:,1:] = 8
        self.history[:,1:] *= 3
        np.testing.assert_array_equal(initial[:,0],choose()[:,0])

    def test_coordinate_gain_against_exhaustive_subset(self):
        # Three choices on two spacecraft. Independent direct calculation over all 28 pairs.
        options = self.options[:,:,:3].copy()
        options[:,1:-1] = 0.
        costs = np.zeros(options.shape[:-1])
        warm = np.zeros((1,D.N),int)
        scores = np.empty((3,3))
        for left,right in product(range(3),repeat=2):
            burns = options[0,np.arange(D.N),[left]+[0]*(D.N-2)+[right]]
            dv = burns*(D.DT*D.THRUST/self.orbit[0,:,6,None])
            position = self.orbit[0,:,:3]+EXPOSURE_SEC[:,None,None]*self.orbit[0,:,3:6]
            position -= (EXPOSURE_SEC[:,None,None]-D.DT/2)*dv
            jac = jacobian(D.baselines(position)[None],np.array([0]))
            matrix = information(jac,np.ones(jac.shape[:-1])).sum(1)[0]
            scores[left,right] = GAIN_SCALE*precision(PRIOR+matrix)
        picks,change = global_plan(self.orbit,options,np.array([0]),PRIOR[None],costs,warm)
        selected = scores[picks[0,0],picks[0,-1]]
        self.assertAlmostEqual(change[0],selected-scores[0,0],places=8)
        self.assertAlmostEqual(selected,scores.max(),places=8)

    def test_boresight_and_body_force(self):
        quat = np.array([1.,0.,0.,1.])/np.sqrt(2)
        np.testing.assert_allclose(rotate(quat,np.array([1.,0.,0.])),[0.,1.,0.],atol=1e-15)
        state = initialize(self.orbit)
        command = np.zeros_like(state[...,:3])
        command[...,0] = .75
        end,_,_,_ = advance(state,command,np.zeros_like(command))
        np.testing.assert_allclose(np.linalg.norm(end[...,7:11],axis=-1),1.,atol=1e-13)
        np.testing.assert_allclose(end[...,6],D.MASS-.75*D.THRUST*D.DT/D.VE,atol=1e-11,rtol=0)
        self.assertGreater(abs(end[...,11:]).max(),0.)

    def test_deployment_preserves_velocity_and_projected_closure(self):
        initial = deployment([91917])
        np.testing.assert_array_equal(initial[...,3:],self.orbit[...,3:])
        np.testing.assert_allclose(D.baselines(initial)[...,:2],
                                   PLANAR_SCALE*D.baselines(self.orbit)[...,:2],atol=1e-8)
        trajectory,_,_ = L.fly('fixed_ensemble',[91917],initial_orbit=initial)
        np.testing.assert_array_equal(trajectory[:,0],initial)

    def test_blind_encounter(self):
        intervals = encounter()
        self.assertLess(min(s['blind_m'] for s in intervals),D.KEEP)
        self.assertGreater(min(s['guard_m'] for s in intervals),D.KEEP)

    def test_point_source_center(self):
        uv = np.random.default_rng(42).normal(size=(256,2))*2e5
        image = restored(reconstruct(uv,np.ones(len(uv),complex)))
        self.assertEqual(np.unravel_index(image.argmax(),image.shape),tuple(np.array(image.shape)//2))
        self.assertAlmostEqual(np.linalg.norm(image),1.)


if __name__=='__main__':
    unittest.main()

import unittest
import numpy as np
from feedback import (measure, axes, unit, update, detect, execute, reference,
                      design, DT, LAG, STRIDE, simulate, ALARM, BIT, MAX, command)
from feedback_study import windows
from stari import STAR
import dynamics as D


class Feedback(unittest.TestCase):
    def test_measurement_derivatives(self):
        x = np.array([50.,100.,-35.,.032,.003,.07])
        frame = axes(unit(x[:3]))
        _,H = measure(x,frame)
        for j,d in enumerate(np.eye(6)*1e-5):
            diff = (measure(x+d,frame)[0]-measure(x-d,frame)[0])/2e-5
            np.testing.assert_allclose(diff,H[:,j],atol=1e-8)

    def test_augmented_covariance(self):
        x = np.array([50.,100.,-35.,.032,.003,.07,0.,0.])
        frame = axes(unit(x[:3]))
        z = measure(x[:6],frame)[0]+[0.,0.,.001,0.]
        y,P,_ = update(x,np.eye(8)*1e-6,z,np.full(4,.0001),frame)
        self.assertGreater(y[6],.0009)
        np.testing.assert_allclose(P,P.T,atol=1e-16)
        self.assertGreater(np.linalg.eigvalsh(P).min(),0.)

    def test_alert_is_local(self):
        history = np.zeros((4,2,2))
        nis = np.array([[0.,ALARM*.26],[1.,1.]])
        for _ in range(3):
            self.assertFalse(detect(history,nis).any())
        np.testing.assert_array_equal(detect(history,nis),[[False,True],[False,False]])
        self.assertFalse(detect(history,nis).any())

    def test_prediction(self):
        h,_,_ = reference()
        offset,B,_,_ = design(0)
        err = np.array([.01,.02,.03,.00005,0.,-.0001])
        y = h[0,1].copy()
        y[:6] += err
        check = []
        for i in range(1,361):
            y = D.propagate(y,np.zeros(3),DT)
            if i%6==0:
                check.append((y[:3]-h[i,0,:3])@STAR)
        np.testing.assert_allclose(offset+B@err,check,atol=1e-5)

    def test_actuator(self):
        cmds,_,_ = command(np.eye(6),0)
        norms = np.linalg.norm(cmds,axis=-1)
        self.assertLessEqual(norms.max(),MAX+1e-14)
        np.testing.assert_allclose(norms/BIT,np.rint(norms/BIT))
        np.testing.assert_allclose(execute(cmds,np.zeros_like(cmds)),cmds)

    def test_replay(self):
        error = np.random.default_rng(63000).normal(size=(128,3))[126:127]*.0001
        a,_,d,_,_ = simulate(error,63001)
        rms = np.sqrt(np.mean(a[721:,:,0]**2,0))
        np.testing.assert_allclose(rms[:2],[2.08112081,2.30413276],atol=1e-5)
        self.assertLess(rms[3],.03)
        np.testing.assert_array_equal(np.flatnonzero(d[:,3,0])%STRIDE,LAG)
        np.testing.assert_allclose(a[:LAG+1,0],a[:LAG+1,3])
        lost,blocked,count = windows(a,d)
        self.assertEqual(count,75)
        self.assertTrue((blocked>=lost).all())

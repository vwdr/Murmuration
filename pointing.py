"""Linearized rigid-body PD loop about the target, SI units and small angles."""
from functools import lru_cache
import numpy as np
from scipy.linalg import expm
import dynamics as D
import instrument as I

INERTIA = np.array([24., 30., 20.])
ARM = np.array([.00025, -.00012, .00018])
FWHM = 1.15*I.WAVE/2.
WN, ZETA = .027, .8


@lru_cache(None)
def transition(dt):
    # State per principal axis is angle, rate, constant disturbance acceleration.
    return expm(dt*np.array([[0.,1.,0.],[-WN**2,-2*ZETA*WN,1.],[0.,0.,0.]]))


def advance(state, command, disturbance):
    torque = np.cross(ARM,D.THRUST*command)+disturbance
    z = np.concatenate([state,(torque/INERTIA)[...,None]],-1)
    # Six midpoint samples of voltage per integration. Roll preserves boresight.
    series = np.stack([transition(float(t))[0] for t in (np.arange(6)+.5)*D.DT/6])
    angle = z[..., :2, :]@series.T
    theta2 = (angle**2).sum(-2)
    voltage = np.exp(-2*np.log(2)*theta2/FWHM**2)
    return (z@transition(D.DT).T)[..., :2], voltage, np.sqrt(theta2.mean(-1))


def pair_gains(voltage):
    return (voltage[...,D.I,:]*voltage[...,D.J,:]).mean(-1)

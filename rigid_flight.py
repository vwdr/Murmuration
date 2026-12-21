"""Post-survey Earth-centered translation and body-frame Euler dynamics."""
import numpy as np

from dynamics import DT as DT_SEC, THRUST as THRUST_N, VE as EXHAUST_M_S, gravity, closest
from pointing import (ARM as ARM_M, INERTIA as INERTIA_KG_M2, WN as WN_RAD_S,
                      ZETA as DAMPING, FWHM as BEAM_RAD)

SUBSTEPS = 10
QUATERNION_NORM_TOL = 1e-7


def initialize(orbit):
    """Append scalar-first body-to-inertial quaternion and body rates in rad/s."""
    rotation = np.zeros((*orbit.shape[:-1], 7))
    rotation[..., 0] = 1.
    return np.concatenate((orbit, rotation), axis=-1)


def rotate(quat, body_vector):
    """Map a body vector to inertial axes using a unit quaternion."""
    axis = quat[..., 1:]
    cross = np.cross(axis, body_vector)
    return body_vector + 2*(quat[..., :1]*cross + np.cross(axis, cross))


def derivative(state, force_n, torque_nm):
    """Return SI derivatives for position, velocity, mass, quaternion and rates."""
    quat, omega = state[..., 7:11], state[..., 11:]
    scalar, axis = quat[..., :1], quat[..., 1:]
    quat_rate = .5*np.concatenate((-(axis*omega).sum(-1, keepdims=True),
                                     scalar*omega + np.cross(axis, omega)), -1)
    # Choose the shorter rotation to the identity pointing reference.
    restoring = 2*WN_RAD_S**2*np.where(scalar >= 0, axis, -axis)
    feedback = -INERTIA_KG_M2*(restoring + 2*DAMPING*WN_RAD_S*omega)
    alpha = (torque_nm+feedback-np.cross(omega, INERTIA_KG_M2*omega))/INERTIA_KG_M2
    acceleration = gravity(state[..., :3])+rotate(quat, force_n)/state[..., 6:7]
    flow = -np.linalg.norm(force_n, axis=-1, keepdims=True)/EXHAUST_M_S
    return np.concatenate((state[..., 3:6], acceleration, flow, quat_rate, alpha), -1)


def advance(state, throttle, disturbance_nm, substeps=SUBSTEPS):
    """Integrate one held body command. Return state, chord clearance (m), gain and RMS (rad)."""
    force_n = THRUST_N*throttle
    torque_nm = np.cross(ARM_M, force_n)+disturbance_nm
    step_sec = DT_SEC/substeps
    clearance_m = np.full(len(state), np.inf)
    samples_rad = []
    for _ in range(substeps):
        k1 = derivative(state, force_n, torque_nm)
        k2 = derivative(state+.5*step_sec*k1, force_n, torque_nm)
        midpoint = state+.5*step_sec*k2
        k3 = derivative(midpoint, force_n, torque_nm)
        k4 = derivative(state+step_sec*k3, force_n, torque_nm)
        endpoint = state+(step_sec/6)*(k1+2*k2+2*k3+k4)
        norm = np.linalg.norm(endpoint[..., 7:11], axis=-1, keepdims=True)
        if not np.isfinite(endpoint).all() or np.max(abs(norm-1)) > QUATERNION_NORM_TOL:
            raise FloatingPointError('Rigid-body integration diverged')
        endpoint[..., 7:11] /= norm
        clearance_m = np.minimum(clearance_m, closest(state, endpoint))
        # atan2 avoids precision loss near zero pointing error. Pure roll has zero tilt.
        quat = midpoint[..., 7:11]
        samples_rad.append(2*np.arctan2(np.hypot(quat[..., 1], quat[..., 2]),
                                        np.hypot(quat[..., 0], quat[..., 3])))
        state = endpoint
    tilt_rad = np.stack(samples_rad, -1)
    voltage = np.exp(-2*np.log(2)*(tilt_rad/BEAM_RAD)**2)
    return state, clearance_m, voltage, np.sqrt((tilt_rad**2).mean(-1))

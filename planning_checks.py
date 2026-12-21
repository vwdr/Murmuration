"""Numerical refinement and a communication blackout encounter."""
import numpy as np
import dynamics as D
from burn_planning import independent_guard, RANGE_NOISE_M, RATE_NOISE_M_S
from planning_study import CACHE, ROOT, RADII_ARCSEC, STARTS, CUT, write
from network import scenarios
from rigid_flight import initialize, advance, SUBSTEPS

OFFSET_M = 85.
ALONG_M = 130.
CLOSING_M_S = .13
ENCOUNTER_STEPS = 15
DISTURBANCE_SEED = 91903


def encounter():
    """Compare blind drift and independent sensing through a 1,350 s outage."""
    state = initialize(D.initial([DISTURBANCE_SEED]*2))
    state[:,:,0] = D.R0
    state[:,:,1] = np.arange(D.N)*1000.
    state[:,:,2:6] = [0,0,np.sqrt(D.MU/D.R0),0]
    state[:,1,1:3] = [ALONG_M,OFFSET_M]
    state[:,1,4] -= CLOSING_M_S
    rng = np.random.default_rng(DISTURBANCE_SEED)
    traces = []
    for step in range(ENCOUNTER_STEPS):
        error = rng.normal(size=(2,D.N,D.N,6))*np.array([RANGE_NOISE_M]*3+[RATE_NOISE_M_S]*3)
        cmd = independent_guard(state,np.zeros_like(state[...,:3]),error)
        cmd[0] = 0.
        state,gap,_,_ = advance(state,cmd,np.zeros_like(cmd))
        traces.append(dict(end_sec=(step+1)*D.DT,blind_m=gap[0],guard_m=gap[1],
                           guard_g=1000*(D.MASS-state[1,:,6]).sum()))
    return traces


def refine():
    """Halve the rigid step for the first one-burn trajectory with identical commands."""
    with np.load(CACHE/f'{RADII_ARCSEC[0]}.npz') as archive:
        orbit,cmd,attitude = (archive[key][0] for key in ('orbit','commands','attitude'))
    _,torque = scenarios([STARTS.start])
    state = initialize(orbit[None,CUT])
    errors = []
    for k in range(CUT,D.STEPS):
        state,_,_,_ = advance(state,cmd[None,k],torque[:,k],substeps=2*SUBSTEPS)
        delta = state[0,:,:3]-orbit[k+1,:,:3]
        quat_error = state[0,:,7:11]-attitude[k+1-CUT,:,:4]
        errors.append(dict(met_sec=(k+1)*D.DT,position_m=np.linalg.norm(delta,axis=-1).max(),
                           rotation_rad=4*np.arcsin(np.linalg.norm(quat_error,axis=-1)/2).max()))
    return errors


if __name__=='__main__':
    paths = encounter()
    write(ROOT/'encounter.csv',paths)
    print('Minimum separation m',min(p['blind_m'] for p in paths),min(p['guard_m'] for p in paths))
    errors = refine()
    write(ROOT/'refine.csv',errors)
    print('Max position m, attitude rad',max(p['position_m'] for p in errors),
          max(p['rotation_rad'] for p in errors))

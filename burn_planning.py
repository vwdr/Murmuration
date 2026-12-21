"""Finite burn planning in the inertial reference frame, SI except sky angles."""
import numpy as np
import dynamics as D
import local_flock as L
from fisher import (TIMES as EXPOSURE_SEC, FLUX as FLUX_JY, information,
                    jacobian, precision)
from instrument import SIGMA as NOISE_JY

BLOCK_SEC = L.STRIDE*D.DT
SCIENCE_WEIGHT = .14
GAIN_SCALE = SCIENCE_WEIGHT*(NOISE_JY/FLUX_JY)**2 / len(EXPOSURE_SEC)
MAX_SWEEPS = 4
PROXIMITY_M = 400.
RANGE_NOISE_M = .05
RATE_NOISE_M_S = .0005
ROUND_OFF = 1e-10


def independent_guard(orbit, throttle, ranging_noise):
    """Use an independent relative position and velocity channel inside 400 m."""
    relative = orbit[:,None,:,:6]-orbit[:,:,None,:6]+ranging_noise
    inside = np.linalg.norm(relative[...,:3], axis=-1)<PROXIMITY_M
    inside &= ~np.eye(D.N,dtype=bool)
    return L.avoid(relative, inside, throttle)


def local_plan(relative, heard, mass_kg, options, model, history, flock, lookahead):
    """Maximize marginal precision over 10 or 100 sequences. Execute only burn one."""
    delta_v = options*(D.THRUST*D.DT/mass_kg[...,None,None])
    def coast(times):
        return (relative[...,None,None,:,:3]+relative[...,None,None,:,3:]*times[:,None,None]
                -delta_v[...,None,None,:]*(times[:,None,None]-D.DT/2))
    first = coast(EXPOSURE_SEC)
    visible = heard[...,None,None,:] & (np.linalg.norm(first,axis=-1)<D.RANGE)
    increment = information(jacobian(first,model),visible).sum(-3)
    posterior = history[...,None,:,:]+increment
    prior_precision = precision(history)[...,None]
    gain = precision(posterior)-prior_precision
    if lookahead:
        # Neighbor actions are unknown. The second burn is replanned at the next packet.
        mass_after = mass_kg-D.THRUST*L.THROTTLE*D.DT/D.VE
        next_dv = options*(D.THRUST*D.DT/mass_after[...,None,None])
        second = (coast(EXPOSURE_SEC+BLOCK_SEC)[...,None,:,:,:]
                  -next_dv[...,None,:,None,None,:]*(EXPOSURE_SEC[:,None,None]-D.DT/2))
        visible = heard[...,None,None,None,:] & (np.linalg.norm(second,axis=-1)<D.RANGE)
        later = information(jacobian(second,model),visible).sum(-3)
        gain = (precision(posterior[...,None,:,:]+later).max(-1)-prior_precision)/2
    score = flock+GAIN_SCALE*gain
    if not np.isfinite(score).all():
        raise FloatingPointError('Nonfinite decentralized maneuver score')
    return score.argmax(-1)


def global_plan(obs, options, model, history, flock, warm):
    """Coordinate ascent on 28 pair contributions and the same first-burn flock cost."""
    pair = obs[:,D.I,:6]-obs[:,D.J,:6]
    dv = options*(D.THRUST*D.DT/obs[...,6,None,None])
    relative_dv = dv[:,D.I,:,None,:]-dv[:,D.J,None,:,:]
    times = EXPOSURE_SEC[:,None]
    baseline = (pair[:,:,None,None,None,:3]+pair[:,:,None,None,None,3:]*times
                -relative_dv[...,None,:]*(times-D.DT/2))
    slopes = jacobian(baseline,model)
    blocks = information(slopes,np.ones(slopes.shape[:-1]))
    fleet = np.arange(len(obs))[:,None]
    pair_index = np.arange(len(D.I))
    choice = warm.copy()

    def selected():
        return blocks[fleet,pair_index,choice[:,D.I],choice[:,D.J]]

    def objective():
        return (GAIN_SCALE*(precision(history+selected().sum(1))-precision(history))
                +flock[fleet,np.arange(D.N),choice].sum(-1))

    start = objective()
    for _ in range(MAX_SWEEPS):
        previous = choice.copy()
        for station in range(D.N):
            left = np.flatnonzero(D.I==station)
            right = np.flatnonzero(D.J==station)
            fixed = (D.I!=station)&(D.J!=station)
            common = history+selected()[:,fixed].sum(1)
            candidates = (blocks[fleet,left,:,choice[:,D.J[left]]].sum(1)
                          +blocks[fleet,right,choice[:,D.I[right]],:].sum(1))
            scores = GAIN_SCALE*precision(common[:,None]+candidates)+flock[:,station]
            choice[:,station] = scores.argmax(-1)
        if np.array_equal(choice,previous):
            break
    improvement = objective()-start
    if not np.isfinite(improvement).all() or np.any(improvement < -ROUND_OFF):
        raise ArithmeticError('Coordinate update reduced the fleet objective')
    return choice,improvement

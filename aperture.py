"""Projected aperture design for an instructed science band at fixed wavelength."""
import numpy as np
import dynamics as D
import local_flock as L
from burn_planning import BLOCK_SEC

SLOTS = 4
BANDS_M = np.array([140., 720.])
WIDTH_M = np.array([210., 340.])
AZ_RAD = np.arange(6)*np.pi/6
AXES = np.stack([np.cos(AZ_RAD),np.sin(AZ_RAD)])
DIVERSITY = 2.
FLOCK = .15
FLOOR = 1e-10
POPULATION, ELITES, ROUNDS = 32, 6, 3
EXPLORATION = .2
TEACHER = np.array([1., DIVERSITY, FLOCK])


def coverage(baseline_m, valid, band):
    """Radial weight and concave sector occupancy, invariant to baseline reversal."""
    uv_m = baseline_m[...,:2]
    length_m = np.linalg.norm(uv_m,axis=-1)
    channel = np.asarray(band).reshape((-1,)+(1,)*(length_m.ndim-1))
    weight = valid*np.exp(-.5*((length_m-BANDS_M[channel])/WIDTH_M[channel])**2)
    # A conjugate pair measures one Fourier mode. Even powers fold the sky by pi.
    sectors = ((uv_m@AXES)/np.maximum(length_m[...,None],FLOOR))**6
    sectors /= np.maximum(sectors.sum(-1,keepdims=True),FLOOR)
    occupancy = (weight[...,None]*sectors).sum(-2)
    return weight.sum(-1), np.log1p(occupancy).sum(-1)


def features(k,relative,heard,mass_kg,options,flock,band):
    """Each vehicle forecasts only its own burn against coasting radio contacts."""
    horizon_sec = min(SLOTS*BLOCK_SEC,(D.STEPS-k)*D.DT)
    delta_v = options*(D.THRUST*D.DT/mass_kg[...,None,None])
    coast_m = relative[...,:3]+horizon_sec*relative[...,3:]
    predicted_m = coast_m[...,None,:,:]-delta_v[...,None,:]*(horizon_sec-D.DT/2)
    radial, diversity = coverage(predicted_m,heard[...,None,:],band)
    scores = np.stack([radial,diversity,flock],axis=-1)
    return (scores-scores.mean(-2,keepdims=True))/np.maximum(scores.std(-2,keepdims=True),FLOOR)


def optimize(k,estimate,options,flock,band,rng):
    """Cross-entropy search over joint burn sequences. Replan after one block."""
    slots = min(SLOTS,(D.STEPS-k)//L.STRIDE)
    fleet,vehicles,actions = options.shape[:3]
    probabilities = np.full((fleet,slots,vehicles,actions),1/actions)
    rows = np.arange(fleet)[:,None,None,None]
    ids = np.arange(vehicles)
    times_sec = BLOCK_SEC*np.arange(1,slots+1)
    impulse_sec = np.maximum(times_sec[:,None]-times_sec+BLOCK_SEC-D.DT/2,0)
    coast_m = estimate[:,None,:,:3]+times_sec[:,None,None]*estimate[:,None,:,3:6]
    elite = None
    for _ in range(ROUNDS):
        uniform = rng.random((fleet,POPULATION,slots,vehicles,1))
        plans = (uniform>probabilities[:,None].cumsum(-1)).sum(-1)
        if elite is not None:
            plans[:,:ELITES] = elite
        delta_v = options[rows,ids,plans]*(D.THRUST*D.DT/estimate[:,None,None,:,6:7])
        paths = coast_m[:,None]+np.einsum('ij,fpjvc->fpivc',impulse_sec,delta_v)
        pairs = paths[...,D.I,:]-paths[...,D.J,:]
        radial,diversity = coverage(pairs,True,band)
        unsafe = (np.linalg.norm(pairs,axis=-1)<D.KEEP).any(axis=(-1,-2))
        merit = (radial+DIVERSITY*diversity).mean(-1)
        merit[unsafe] = -np.inf
        rank = np.argsort(-merit,axis=1)[:,:ELITES]
        elite = plans[np.arange(fleet)[:,None],rank]
        probabilities = EXPLORATION/actions+(1-EXPLORATION)*np.eye(actions)[elite].mean(1)
    # If the sampled population is infeasible, revert to flock steering under the guard.
    return np.where(np.isfinite(merit.max(1))[:,None],elite[:,0,0],flock.argmax(-1))

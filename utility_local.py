"""Directed one-hop science game at a single decision epoch."""
import numpy as np
import dynamics as D
import instrument as I
import local_flock as L
from rigid_flight import rotate
from network import neighbors, scenarios
from imaging_audit import CUT, SPLIT, observing
from missing_burns import BURN, DIRECTIONS
from missing_entropy import information, estimate, posterior
from inverse_bench import PHOT_SIGMA_JY
from inverse_flights import track

NAV_SD = np.array([.01]*3+[.0001]*3)  # m, m/s
PREDICT_SD = np.array([.05]*3+[.0005]*3)  # relative m, m/s
FORECAST_STEPS = np.array([3,7,11,15])
SCENARIOS = 4
BUFFER_M = 150.
WIDTH_M = I.WAVE/(2*np.pi*.65*I.ARC)
RADIUS_RAD = np.arange(-3,4)*.28*I.ARC
CENTERS_RAD = np.array(np.meshgrid(RADIUS_RAD,RADIUS_RAD)).reshape(2,-1)
SIGMA_RAD = .12*I.ARC
ACTIONS = L.THROTTLE*DIRECTIONS
COUNT = len(ACTIONS)


def local_matrix(baselines_m):
    uv = baselines_m/I.WAVE
    taper = np.exp(-2*np.pi**2*SIGMA_RAD**2*np.sum(uv**2,axis=-1))
    return taper[...,None]*np.exp(-2j*np.pi*(uv@CENTERS_RAD))


def forecast(own,peer,perturb):
    """Linearized ECI differential gravity, constant initial body axes during the burn."""
    delta = peer[:6]-own[:6]+perturb
    pos = delta[:,None,None,:3]
    vel = delta[:,None,None,3:]
    radial = own[:3]/np.linalg.norm(own[:3])
    tidal = D.MU/np.linalg.norm(own[:3])**3*(3*np.outer(radial,radial)-np.eye(3))
    thrust = D.THRUST*(rotate(peer[7:11],ACTIONS)[None,:,:]/peer[6]
                       -rotate(own[7:11],ACTIONS)[:,None,:]/own[6])
    midpoints = []
    gap = np.linalg.norm(pos,axis=-1)
    for k in range(D.STEPS-BURN):
        acceleration = pos@tidal+thrust*(k==0)
        end = pos+D.DT*vel+.5*D.DT**2*acceleration
        vel = vel+D.DT*(acceleration+.5*(end-pos)@tidal)
        if k in FORECAST_STEPS:
            midpoints.append((pos+end)[...,:2]/2)
        gap = np.minimum(gap,np.linalg.norm(end,axis=-1))
        pos = end
    return np.stack(midpoints,axis=-2),np.mean(gap<BUFFER_M,axis=0)


def history(seed,layout):
    path,commands,_ = track(seed,layout)
    nav = np.random.default_rng([seed,800]).normal(size=(D.STEPS+1,D.N,6))*NAV_SD
    state = path[SPLIT-CUT:BURN-CUT+1].copy()
    state[...,:6] += nav[SPLIT:BURN+1]
    links = scenarios([seed])[0][0,SPLIT:BURN+1]
    ids,_,heard,_ = neighbors(state,links)
    adj = np.zeros_like(links)
    np.put_along_axis(adj,ids,heard,axis=-1)
    mask = observing(commands[None])[0,SPLIT:BURN]
    mid = (state[:-1,:,:3]+state[1:,:,:3])/2
    baseline = D.baselines(mid)[mask][...,:2]
    listens = np.stack([
        ((D.I==i)&adj[:-1,i][:,D.J])|((D.J==i)&adj[:-1,i][:,D.I]) for i in range(D.N)])
    return state[-1],adj[-1],baseline,listens[:,mask]


def packets(seed,layout):
    state,adj,baseline,seen = history(seed,layout)
    edges = []
    for i,j in zip(*np.where(adj),strict=True):
        rng = np.random.default_rng([seed,int(i),int(j),629])
        deviation = rng.normal(size=(SCENARIOS//2,6))*PREDICT_SD
        future,risk = forecast(state[i],state[j],np.r_[deviation,-deviation])
        peer_m = baseline[seen[j]&~seen[i]]
        overlap = np.zeros(future.shape[:-1])
        if len(peer_m):
            # A real sky makes opposite spatial frequencies conjugate.
            distance = np.sum((future[...,None,:]-np.vstack([peer_m,-peer_m]))**2,-1)
            overlap = np.exp(-distance.min(-1)/(2*WIDTH_M**2))
        edges.append((i,j,local_matrix(future),risk,overlap.mean(axis=(0,3))))
    dv = D.THRUST*D.DT*np.linalg.norm(ACTIONS,axis=1)/state[:,6,None]
    return local_matrix(baseline),seen,edges,dv


def tables(packet,vis,phot):
    matrix,seen,edges,dv = packet
    if len(vis)!=len(matrix):
        raise ValueError('History must end before the burn')
    scores = np.zeros((3,D.N,D.N,COUNT,COUNT))
    for i,local in enumerate(seen):
        if not local.any():
            continue
        gram = information(matrix[local])+PHOT_SIGMA_JY**-2
        flux = estimate(matrix[local],vis[local],phot)
        covariance = posterior(gram,flux)
        for origin,j,future,risk,overlap in edges:
            if i!=origin:
                continue
            # Joint real and imaginary quadratures for four forecast integrations.
            design = np.concatenate([future.real,future.imag],axis=-2)/I.SIGMA
            predictive = design@covariance@design.swapaxes(-2,-1)
            chol = np.linalg.cholesky(predictive+np.eye(design.shape[-2]))
            gain = np.log(chol.diagonal(axis1=-2,axis2=-1)).sum(-1).mean(0)
            scores[:,i,j] = gain,risk,overlap
    return scores,dv

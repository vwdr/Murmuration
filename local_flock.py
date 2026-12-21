"""Decentralized, synchronous best replies with a shared telescope utility."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import j1
import dynamics as D
import instrument as I

STRIDE = 4
THROTTLE = .75
# One planned action per block, including coast. Each agent spends its own allowance.
BUDGET = 15*D.THRUST*D.DT/D.VE
SCIENCE = np.arange(D.STEPS)%STRIDE!=0
TIMES = np.array([540.,1080.,1620.])
PRIOR = .64
WIDTH = .055


def bird(n,alignment):
    """Self-inclusive utility from the original Reactive Flocking project."""
    return .2*n-.1*n**2+n*alignment-np.log(n)


def response(b,theta=PRIOR):
    """Squared radius derivative of a Gaussian-smoothed unit-flux ring."""
    k = (2*np.pi*I.ARC/I.WAVE)*np.linalg.norm(b[...,:2],axis=-1)
    return (k*j1(theta*k)*np.exp(-.5*(WIDTH*k)**2))**2


@lru_cache(None)
def sensitivity_bank():
    """Preflight sky prior. No true radius or other spacecraft states."""
    def spectrum(r,width):
        return I.fft(np.pad(I.lens(r*I.ARC,width),I.PIX*(I.PAD-1)//2))
    values = []
    for r in [.54,.59,.64,.69,.74]:
        for width in [1.,1.3]:
            deriv = (spectrum(r+.002,width)-spectrum(r-.002,width))/.004
            values.append(abs(deriv)**2)
    return values


@lru_cache(None)
def ensemble_table():
    return np.mean(sensitivity_bank(),axis=0)


def ensemble(b,weights=None):
    xy = b[...,:2][...,::-1]*(I.FIELD*I.PAD/I.WAVE)+I.PIX*I.PAD/2
    if xy.min()<1 or xy.max()>=I.PIX*I.PAD-1:
        raise ValueError("Projected pair outside prior")
    q = np.moveaxis(xy,-1,0)
    if weights is None:
        return map_coordinates(ensemble_table(),q,order=1)
    # Agent-specific mixture over sky hypotheses. No reduction across agents.
    if weights.shape != b.shape[:-4]+(10,):
        raise ValueError("Expected one set of ten weights per agent")
    result = np.zeros(b.shape[:-1])
    for j,table in enumerate(sensitivity_bank()):
        result += weights[...,j,None,None,None]*map_coordinates(table,q,order=1)
    return result


def actions(rel,ok):
    # Eight sky-plane headings plus both boresight directions and flock steering.
    phi = np.arange(8)*np.pi/4
    directions = np.vstack((np.zeros(3),np.c_[np.cos(phi),np.sin(phi),phi*0],
                            [0,0,1],[0,0,-1]))
    base = np.broadcast_to(directions,(*ok.shape[:-1],len(directions),3))
    return THROTTLE*np.concatenate([base,D.teacher(rel,ok)[...,None,:]],axis=-2)


def utility(rel,ok,act,mass,mode,remaining,weights=None,*,memory=None):
    """Inputs have arbitrary agent axes, then action or neighbor. No fleet state."""
    # Predictor uses relative inertial coast plus self finite acceleration, neglecting tides.
    # Truth integration retains J2. Neighbor thrust is unknown.
    v = rel[...,None,None,:,3:]
    t = np.minimum(TIMES,remaining)[:,None,None]
    dv = act[...,None,None,:]*(D.THRUST*D.DT/mass[...,None,None,None,None])
    r = rel[...,None,None,:,:3]+v*t-dv*(t-D.DT/2)
    valid = ok[...,None,None,:]
    d = np.linalg.norm(r,axis=-1)
    speed2 = ((v-dv)**2).sum(-1)
    linked = valid & (d<D.RANGE)
    n = 1+linked.sum(-1)
    similarity = np.exp(-speed2/(2*.1**2))
    align = (1+(similarity*linked).sum(-1))/n
    flock = bird(n,1. if mode=='unaligned' else align)
    x = np.maximum(d,1)/D.SEP
    spacing = (.6*(x-1)**2+.14*(x+1/x-2))*valid
    if mode=='unspaced':
        spacing *= 0
    # Keep the close-approach penalty even for the spacing ablation.
    hazard = (np.maximum(0,(210-d)/100)**2*valid).sum(-1)
    drift = ((v[...,2]-dv[...,2])/.1)**2
    gain = ensemble(r,weights) if mode=='ensemble' else response(r,.40 if mode=='wrong' else PRIOR)
    if memory is not None:
        gain = gain*memory.discount(r)
    if mode=='flock':
        gain *= 0
    score = (.18*flock-spacing.sum(-1)-30*hazard+
             ((.14*gain-.025*drift)*linked).sum(-1))
    return score.mean(-1)-.025*np.linalg.norm(act,axis=-1)


def decide(rel,ok,mass,mode,remaining,weights=None,*,memory=None):
    options = actions(rel,ok)
    if mode.startswith('fixed_'):
        options = options[...,:11,:]
    scores = utility(rel,ok,options,mass,mode.removeprefix("fixed_"),remaining,weights,memory=memory)
    if mode.startswith('fixed_'):
        idx = 1+scores[...,1:].argmax(-1)
        best = np.take_along_axis(options,idx[...,None,None],axis=-2)[...,0,:]
        return best,scores[...,1:].max(-1)-scores[...,0]
    idx = scores.argmax(-1)
    best = np.take_along_axis(options,idx[...,None,None],axis=-2)[...,0,:]
    return best,scores.max(-1)-scores[...,0]


def avoid(rel,ok,u):
    # Emergency steering away from the closest predicted point on a relative chord.
    r,v = rel[...,:3],rel[...,3:]
    tau = np.clip(-(r*v).sum(-1)/((v*v).sum(-1)+1e-20),0,900)
    near = r+tau[...,None]*v
    gaps = np.where(ok,np.linalg.norm(near,axis=-1),np.inf)
    pick = gaps.argmin(-1)
    axis = np.take_along_axis(near,pick[...,None,None],axis=-2)[...,0,:]
    urgent = gaps.min(-1)<160
    return np.where(urgent[...,None],-axis/np.maximum(1e-12,D.norm(axis)),u)


def fly(mode,seeds,noise=1.,*,update_at=None,weights=None,memory=None,initial_orbit=None):
    if memory is not None and weights is None:
        raise ValueError("Memory requires an adaptive ensemble")
    if weights is not None:
        if mode!='fixed_ensemble' or update_at is None or update_at%STRIDE or not 0<update_at<D.STEPS:
            raise ValueError("Use a valid ensemble decision boundary")
        if weights.shape!=(len(seeds),D.N,10) or (weights<0).any() or not np.allclose(weights.sum(-1),1):
            raise ValueError("Invalid local mixture")
    y = D.initial(seeds) if initial_orbit is None else initial_orbit.copy()
    previous_position_m = None
    history,commands,gains = [y],[],[]
    rngs = [np.random.default_rng([s,800]) for s in seeds]
    if mode.startswith('survey'):
        import torch
        from learn import load
        actor = load(mode)
    for k in range(D.STEPS):
        u = np.zeros_like(y[...,:3])
        if k%STRIDE==0 or mode!="coast":
            # Model local state-estimate errors from exchanging noisy navigation packets.
            obs = y.copy()
            eps = np.stack([g.normal(size=(D.N,6)) for g in rngs])
            obs[...,:6] += eps*np.array([.01]*3+[.0001]*3)*noise
            if memory is not None:
                if previous_position_m is not None and SCIENCE[k-1]:
                    memory.observe(previous_position_m, obs[..., :3], commands[-1], k-1)
                previous_position_m = obs[..., :3]
            rel,ok = D.edges(obs)
            rel = np.where(ok[...,None],rel,0.)
            gain = np.zeros_like(y[...,6])
            if k%STRIDE:
                pass
            elif mode.startswith('survey'):
                inp = np.concatenate([rel,ok[...,None]],-1)
                with torch.no_grad():
                    u = THROTTLE*D.limit(actor(torch.tensor(inp,dtype=torch.float32)).numpy().astype(float))
            elif mode!='coast':
                current = weights if weights is not None and k>=update_at else None
                u,gain = decide(rel,ok,y[...,6],mode,(D.STEPS-k)*D.DT,current,
                                memory=memory if current is not None else None)
            if mode!="coast":
                u = avoid(rel,ok,u)
            left = np.maximum(0,BUDGET-(D.MASS-y[...,6:]))
            u *= np.minimum(1.,left*D.VE/(D.THRUST*D.DT*D.norm(u)+1e-25))
            if k%STRIDE==0: gains.append(gain)
        y = D.propagate(y,u)
        history.append(y)
        commands.append(u)
    return np.stack(history,1),np.stack(commands,1),np.stack(gains,1)

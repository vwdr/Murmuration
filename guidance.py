"""One-command predictive filter in a circular reference frame. SI throughout."""
from functools import lru_cache
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
import dynamics as D

N0 = np.sqrt(D.MU/D.R0**3)
HORIZON = 1800
GUARD = 125.


@lru_cache(None)
def transition(t):
    """HCW dynamics plus constant local acceleration as augmented states."""
    a = np.zeros((9,9))
    a[:3,3:6] = np.eye(3)
    a[3,0], a[3,4], a[4,3], a[5,2] = 3*N0**2,2*N0,-2*N0,-N0**2
    a[3:6,6:] = np.eye(3)
    return expm(a*t)


def frame(y):
    c = y[:,:6].mean(0)
    r = c[:3]/np.linalg.norm(c[:3])
    n = np.cross(r,c[3:])
    n /= np.linalg.norm(n)
    return np.stack([r,np.cross(n,r),n])


def relative(y,basis):
    pos = (y[D.I,:3]-y[D.J,:3])@basis.T
    vel = (y[D.I,3:6]-y[D.J,3:6])@basis.T-np.cross([0,0,N0],pos)
    return np.c_[pos,vel]


@lru_cache(None)
def predictor(horizon):
    if horizon<=0 or horizon%90: raise ValueError('Expected whole control intervals')
    f = np.stack([transition(t)[:3,:6] for t in range(0,horizon+1,90)])
    return f@transition(D.DT)[:6,:6],f@transition(D.DT)[:6,6:]


def protect(y,nominal,horizon=HORIZON):
    """Euclidean projection onto linearized coast clearances and thrust balls."""
    A,B = predictor(horizon)
    basis = frame(y)
    state = relative(y,basis)
    factor = D.THRUST/y[:,6]
    target = D.limit(nominal)@basis.T
    acceleration = factor[:,None]*target
    future = A@state.T + B@(acceleration[D.I]-acceleration[D.J]).T
    dist = np.linalg.norm(future,axis=1)
    if dist.min()>=GUARD:
        return nominal,0,0.
    # Even both engines at their limits cannot move other pairs this far.
    reach = 4*factor.max()*np.linalg.norm(B,axis=(1,2))
    t,p = np.where(dist<=GUARD+reach[:,None]+.01)
    direction = future[t,:,p]/np.maximum(1.e-9,dist[t,p,None])
    effect = np.einsum('ij,ijk->ik',direction,B[t])
    mat = np.zeros((len(p),D.N,3))
    i,j = D.I[p],D.J[p]
    mat[np.arange(len(p)),i] = effect*factor[i,None]
    mat[np.arange(len(p)),j] = -effect*factor[j,None]
    mat = mat.reshape(len(p),-1)
    limit = GUARD-dist[t,p]+mat@target.ravel()
    # Nonnegative shared slack prevents an infeasible target from silently
    # yielding the original command. Slack unit = 1 meter.
    base = target.ravel()
    start = np.r_[base,max(0.,GUARD-dist.min())]
    linear = np.c_[mat,np.ones(len(t))]
    def obj(x):
        d = x[:-1]-base
        return .5*d@d+5*x[-1], np.r_[d,5.]
    def jac(x):
        a = np.zeros((D.N,len(x)))
        a[np.arange(D.N)[:,None],np.arange(3*D.N).reshape(-1,3)] = -2*x[:-1].reshape(-1,3)
        return a
    sol = minimize(obj,start,jac=True,method='SLSQP',bounds=[(None,None)]*len(base)+[(0,None)],
                   constraints=[dict(type='ineq',fun=lambda x:linear@x-limit,jac=lambda x:linear),
                                dict(type='ineq',fun=lambda x:1-(x[:-1].reshape(-1,3)**2).sum(1),jac=jac)],
                   options={'ftol':1e-8,'maxiter':80})
    if not sol.success:
        raise RuntimeError(f'Guidance failed: {sol.message}, nominal minimum {dist.min()}')
    u = D.limit(sol.x[:-1].reshape(-1,3))
    return u@basis,1,max(0.,float(np.max(limit-mat@u.ravel())))


def shield(y,u,log=None,horizon=HORIZON):
    out,changed,slack = zip(*(protect(a,b,horizon) for a,b in zip(y,u)))
    if log is not None:
        log.append(np.stack((changed,slack),-1))
    return np.stack(out)


def loss_audit(h,dt=90,horizon=HORIZON):
    """For every post-command epoch launch independent free-drift arcs.

    Compare each passive spacecraft to each nominal peer as well as to
    every passive peer. Single-fault comparisons end at mission end.
    """
    if D.DT%dt or horizon%dt or horizon<=0 or horizon>D.DT*(h.shape[1]-1): raise ValueError('Step must divide control interval and horizon')
    batch,steps = h.shape[0],h.shape[1]-1
    free = h[:,1:].copy()
    all_min = np.full((batch,steps),np.inf)
    single = np.full((batch,steps,D.N),np.inf)
    zero = np.zeros_like(free[...,:3])
    # Use Hermite interpolation for the recorded active trajectories.
    def position(t):
        k = int(t//D.DT)
        q = t/D.DT-k
        y = h[:,1+k:]
        if q==0: return y[...,:3]
        return ((1-3*q*q+2*q**3)*y[:,:-1,:,:3]+(3*q*q-2*q**3)*y[:,1:,:,:3]
                +D.DT*((q-2*q*q+q**3)*y[:,:-1,:,3:6]+(q**3-q*q)*y[:,1:,:,3:6]))
    def chords(a,b):
        delta = b-a
        s = np.clip(-(a*delta).sum(-1)/((delta**2).sum(-1)+1e-25),0,1)
        return np.linalg.norm(a+delta*s[...,None],axis=-1)
    previous = position(0)
    for t in range(dt,horizon+1,dt):
        nxt = D.propagate(free,zero,dt=dt)
        all_min = np.minimum(all_min,D.closest(free,nxt))
        active = position(t)
        n = active.shape[1]
        a = free[:,:n,:,None,:3]-previous[:,:n,None,:,:]
        b = nxt[:,:n,:,None,:3]-active[:,:,None,:,:]
        minimum = chords(a,b)
        minimum[:,:,np.arange(D.N),np.arange(D.N)] = np.inf
        single[:,:n] = np.minimum(single[:,:n],minimum.min(-1))
        previous,free = active,nxt
    return all_min,single[:,:-1]

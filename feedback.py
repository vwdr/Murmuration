"""S1 closed-loop study. State vectors in inertial SI. All errors are simulated."""
from functools import lru_cache
from scipy.stats import chi2
from pathlib import Path
import numpy as np
import dynamics as D
from stari import PERIOD, STAR, start, coast, trim

OUT = Path('runs/feedback')
DT = PERIOD/720
STEPS = 3600
STRIDE, LAG, HORIZON = 120, 2, 360
NAMES = ('coast','trim','truth','filter','trigger')
NOISE = np.array([.01, .0001, .0001, .0001])  # m, m/s, rad, rad
BIT, MAX = 1e-5, 3e-4
GAIN_SD, ANGLE_SD = .05, np.deg2rad(60/3600)
EYE = np.eye(6)
ALARM = chi2.isf(1e-5,16)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def axes(u):
    # Deterministic tangent frame. The S1 line of sight stays off the z pole.
    e = unit(np.cross(u,[0.,0.,1.]))
    return np.stack((e,np.cross(u,e)),axis=-2)


def measure(x,basis):
    r,v = x[...,:3],x[...,3:]
    d = np.linalg.norm(r,axis=-1,keepdims=True)
    u = r/d
    rate = (u*v).sum(-1,keepdims=True)
    angles = (basis*u[...,None,:]).sum(-1)
    H = np.zeros((*x.shape[:-1],4,6))
    H[...,0,:3] = u
    H[...,1,:3] = (v-rate*u)/d
    H[...,1,3:] = u
    H[...,2:,:3] = (basis-angles[...,None]*u[...,None,:])/d[...,None]
    return np.concatenate((d,rate,angles),axis=-1),H


def update(x,P,z,sd,basis):
    pred,H = measure(x[...,:6],basis)
    if x.shape[-1]==8:
        pred[...,2:] += x[...,6:]
        H = np.pad(H,[(0,0)]*(H.ndim-1)+[(0,2)])
        H[...,2:,6:] = np.eye(2)
    residual = (z-pred)[...,None]
    R = np.diag(sd**2)
    S = H@P@H.swapaxes(-1,-2)+R
    K = np.linalg.solve(S,H@P).swapaxes(-1,-2)
    A = np.eye(x.shape[-1])-K@H
    cov = A@P@A.swapaxes(-1,-2)+K@R@K.swapaxes(-1,-2)
    nis = (residual.swapaxes(-1,-2)@np.linalg.solve(S,residual))[...,0,0]
    return x+(K@residual)[...,0],cov,nis


def linearize(y):
    # Differentiate a full discrete RK4 step around the reference deputy.
    eps = np.array([1.,1.,1.,.01,.01,.01])
    bump = np.pad(np.diag(eps),((0,0),(0,1)))
    def f(d):
        return D.propagate(y[:,None,:]+d,np.zeros((len(y),6,3)),DT)[...,:6]
    return ((f(bump)-f(-bump))/(2*eps[:,None])).transpose(0,2,1)


@lru_cache(None)
def reference():
    pair = start([100.])
    initial = trim(pair)[1][0]
    h = coast(pair[0],6)
    F = linearize(h[:,1])
    return h,F,initial


@lru_cache(None)
def design(k):
    """Maps current error and ONE delayed impulse to a future path history."""
    h,F,_ = reference()
    state,imp = EYE.copy(),np.zeros((6,3))
    rows = []
    for j in range(k,k+HORIZON):
        if j==k+LAG:
            imp[3:] = np.eye(3)
        state,imp = F[j]@state,F[j]@imp
        if (j-k+1)%6==0:
            rows.append(np.column_stack([state[:3],imp[:3]]))
    M = np.stack(rows)
    y = h[k+6:k+HORIZON+1:6]
    offset = (y[:,1,:3]-y[:,0,:3])@STAR
    path = STAR@M
    # Penalize full baseline displacement to avoid sacrificing transverse geometry.
    A = np.vstack([path,.15*M.reshape(-1,9)])
    G = A[:,6:]
    gain = -np.linalg.solve(G.T@G+150.**2*np.eye(3),G.T)
    return offset,path[:,:6],gain@A[:,:6],gain[:,:len(offset)]@offset


def command(err,k):
    offset,B,K,b = design(k)
    peak = abs(err@B.T+offset).max(-1)
    raw = err@K.T+b
    size = np.linalg.norm(raw,axis=-1,keepdims=True)
    mag = np.minimum(np.rint(size/BIT)*BIT,MAX)
    return raw*mag/np.maximum(size,1e-20),peak,size[...,0]>MAX


def execute(u,noise):
    """Unobserved fractional impulse magnitude and two small direction errors."""
    d = np.linalg.norm(u,axis=-1,keepdims=True)
    axis = np.where(d>0,u/np.maximum(d,1e-30),[1.,0.,0.])
    tangent = axes(axis)
    direction = unit(axis+ANGLE_SD*(noise[...,1:,None]*tangent).sum(-2))
    return direction*d*(1+GAIN_SD*noise[...,:1])


def detect(history,nis):
    history[:-1] = history[1:].copy()
    history[-1] = nis
    alert = history.sum(0)>ALARM
    history[:,alert] = 0
    return alert


def simulate(errors,seed,scale=1.,bias=0.,augment=False,reverse=False,
             alarms=None,change=None):
    """Advance truth and estimates separately. Same disturbances across policies."""
    h,F,initial = reference()
    n = len(errors)
    rng = np.random.default_rng(seed)
    sd = NOISE*scale
    y = np.broadcast_to(h[0,1],(5,n,7)).copy()
    y[...,3:6] += errors
    y[1,:,3:6] += initial  # historical baseline, perfect initial trim
    est = np.broadcast_to(h[0,1],(2,n,7)).copy()
    P = np.broadcast_to(np.diag([1e-12]*3+[1e-8]*3),(2,n,6,6)).copy()
    if alarms is not None and not augment:
        raise ValueError('Alarm requires the augmented filter')
    history = np.zeros((4,2,n))
    offsets = np.zeros((2,n,2))
    if augment:
        P = np.broadcast_to(np.diag([1e-12]*3+[1e-8]*3+[.0003**2]*2),(2,n,8,8)).copy()
        F8 = np.broadcast_to(np.eye(8),(len(F),8,8)).copy()
        F8[:,:6,:6] = F
        F = F8
    trace = np.empty((STEPS+1,5,n))
    sep = np.empty_like(trace)
    dv = np.zeros_like(trace)
    dv[0,1] = np.linalg.norm(initial)
    sat = np.zeros((5,n),int)
    stats = []
    for k in range(STEPS+1):
        chief = h[k,0,:6]
        r = y[...,:6]-chief
        trace[k] = r[...,:3]@STAR
        sep[k] = np.linalg.norm(r[...,:3],axis=-1)
        if k%4==0:
            x = est[...,:6]-chief
            basis = axes(unit(x[...,:3]))
            z = measure(r[3:],basis)[0]+rng.normal(size=(n,4))*sd
            shift = np.asarray(bias) if np.ndim(bias) else np.array([bias,0.])
            if change is not None:
                epoch,replacement = change
                shift = np.where((k>=epoch)[:,None],replacement,shift)
            z[...,2:] += shift*(-1 if reverse and k>=1800 else 1)
            if augment:
                x = np.concatenate([x,offsets],-1)
            post,cov,nis = update(x,P,z,sd,basis)
            if alarms is not None:
                alert = detect(history,nis)
                alarms.append(alert)
                if alert.any():
                    P[...,6:,6:] += alert[...,None,None]*np.eye(2)*.0006**2
                    post,cov,_ = update(x,P,z,sd,basis)
            x,P = post,cov
            if augment:
                x,offsets = x[...,:6],x[...,6:]
            est[...,:6] = chief+x
            e = x-r[3:]
            if k>720:
                nees = (e*np.linalg.solve(P[...,:6,:6],e[...,None])[...,0]).sum(-1)
                stats.append(np.stack([nis,nees,(e[...,:3]**2).sum(-1),
                                       (e[...,3:]**2).sum(-1),e[...,:3]@STAR,
                                       (abs(e)<1.96*np.sqrt(P.diagonal(axis1=-2,axis2=-1)[...,:6])).mean(-1)],-1))
        if k==STEPS:
            break
        if k%STRIDE==0:
            observed = np.concatenate([y[2:3],est])
            pending,peak,clipped = command(observed[...,:6]-h[k,1,:6],k)
            pending[2,peak[2]<.18] = 0.
            sat[2:] += clipped & (np.linalg.norm(pending,axis=-1)>0)
        if k%STRIDE==LAG:
            actual = execute(pending,rng.normal(size=(n,3)))
            y[2:,:,3:6] += actual
            dv[k,2:] = np.linalg.norm(actual,axis=-1)
            est[...,3:6] += pending[1:]
            u = pending[1:]
            outer = u[...,None]*u[...,None,:]
            P[...,3:6,3:6] += GAIN_SD**2*outer+ANGLE_SD**2*((u*u).sum(-1)[...,None,None]*np.eye(3)-outer)
        y = D.propagate(y,np.zeros_like(y[...,:3]),DT)
        est = D.propagate(est,np.zeros_like(est[...,:3]),DT)
        P = F[k]@P@F[k].T
    return trace,sep,dv,sat,np.mean(stats,axis=0)

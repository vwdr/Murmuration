"""One causal local science update from completed exposures. SI except angle grid."""
import numpy as np
from scipy.special import softmax
import dynamics as D
import instrument as I
from local_flock import fly
from local_study import observing
from radius import coords, predict, station_phase

CUT = 32
BANK = [(r,w) for r in (.54,.59,.64,.69,.74) for w in (1.,1.3)]


def measurements(h,seeds,radius,width):
    """Instrument simulator only. Shared station phases induce pair correlations."""
    b = D.baselines(h)
    q = coords((b[:,1:]+b[:,:-1])/2)
    edge = predict(radius,coords(b),width)
    signal = .15*(edge[:,1:]+4*predict(radius,q,width)+edge[:,:-1])/6
    n = h.shape[1]-1
    phase = np.stack([station_phase(s,50)[:n] for s in seeds])
    thermal = np.stack([np.random.default_rng([s,930]).normal(size=(2,D.STEPS,len(D.I)))[:,:n]
                        for s in seeds])
    return signal*phase+I.SIGMA*(thermal[:,0]+1j*thermal[:,1])


def packets(h,u,seeds,vis,*,with_pairs=False):
    """Route only operational local pairs. Recreate the flight navigation stream."""
    if u.shape[1]!=CUT or h.shape[1]!=CUT+1 or vis.shape[1]!=CUT:
        raise ValueError('Only the completed first stage is admissible')
    eps = np.stack([np.random.default_rng([s,800]).normal(size=(CUT+1,D.N,6)) for s in seeds])
    p = h[...,:3]+eps[...,:3]*.01
    mid = (p[:,1:]+p[:,:-1])/2
    total = len(D.I)
    ids = np.zeros((D.N,D.N),int)
    ids[D.I,D.J] = ids[D.J,D.I] = np.arange(total)
    # Nearest partners determined at the start of each integration.
    dist = np.linalg.norm(p[:,:-1,:,None]-p[:,:-1,None,:],axis=-1)+np.eye(D.N)*1e10
    j = dist.argsort(-1)[...,:D.K]
    i = np.arange(D.N)[:,None]
    pairs = ids[i,j]
    batch = np.arange(len(h))[:,None,None,None]
    step = np.arange(CUT)[None,:,None,None]
    ok = (np.take_along_axis(dist,j,-1)<D.RANGE)&observing(u)[batch,step,pairs]
    # Preserve the correlator's canonical orientation for both endpoints.
    b = D.baselines(mid)[batch,step,pairs]
    v = vis[batch,step,pairs]
    routed = tuple(np.swapaxes(a,1,2) for a in
                 (np.where(ok[...,None],b,0.),np.where(ok,v,0.),ok))
    if with_pairs:
        return (*routed,np.where(ok,pairs,-1).swapaxes(1,2))
    return routed


def infer_local(b,v,ok):
    """Independent profile-likelihood weights with nonnegative unknown flux."""
    scores = []
    q = coords(b)
    for r,w in BANK:
        template = predict(r,q,w)
        dot = np.sum(np.where(ok,(v*template.conj()).real,0.),axis=(-1,-2))
        power = np.sum(abs(template)**2*ok,axis=(-1,-2))
        scores.append(np.maximum(dot,0)**2/(2*I.SIGMA**2*power+1e-30))
    return softmax(np.stack(scores,-1),axis=-1)


def update(h,u,seeds,vis):
    b,v,ok = packets(h[:,:CUT+1],u[:,:CUT],seeds,vis[:,:CUT])
    return infer_local(b,v,ok),ok.sum((-1,-2))


def branch(h,u,seeds,vis):
    weights,count = update(h,u,seeds,vis)
    new,commands,_ = fly('fixed_ensemble',seeds,update_at=CUT,weights=weights)
    np.testing.assert_array_equal(h[:,:CUT+1],new[:,:CUT+1])
    np.testing.assert_array_equal(u[:,:CUT],commands[:,:CUT])
    return new,commands,weights,count

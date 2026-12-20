"""Selected fault response: remaining vehicles stop thrust after a delay."""
import numpy as np
import csv
import dynamics as D
from evaluate import simulate
from guidance_study import OUT


def delayed_loss(h,delay=90,window=3600,dt=30):
    """At each burn boundary one vehicle fails. Others continue for delay seconds.

    Free trajectories from subsequent boundaries are re-used across all failures.
    Include full window even for events close to mission end, where all coast
    after the last planned command. Check both failed-to-peer and peer-to-peer.
    """
    if delay<0 or delay%90 or 90%dt or delay>window or window%dt:
        raise ValueError('Use complete command intervals and a compatible audit step')
    n = h.shape[1]-1
    fail = h[:,1:].copy()
    batch = h.shape[0]
    count = np.arange(n)
    offset = np.minimum(count+delay//90,n-1)
    planned = h[:,1+offset].copy()
    lag = (offset-count)*90
    zero = np.zeros_like(fail[...,:3])
    peer = fail.copy()
    bound = np.full((batch,n,D.N),np.inf)
    for t in range(dt,window+1,dt):
        end = D.propagate(fail,zero,dt)
        # Peers start their common coast at their individual cut epoch.
        coasting = t>lag
        moved = D.propagate(planned,zero,dt)
        planned[:,coasting] = moved[:,coasting]
        curr = planned.copy()
        active = ~coasting
        if active.any():
            j = count[active]+(t-1)//90+1
            q = ((t-1)%90+1)/90
            a,b = h[:,j],h[:,j+1]
            curr[:,active,:,:3] = ((1-3*q*q+2*q**3)*a[...,:3]+(3*q*q-2*q**3)*b[...,:3]
                              +90*((q-2*q*q+q**3)*a[...,3:6]+(q**3-q*q)*b[...,3:6]))
        # Reuse the same active path for the seven unaffected craft.
        a = fail[:,:,:,None,:3]-peer[:,:,None,:,:3]
        b = end[:,:,:,None,:3]-curr[:,:,None,:,:3]
        delta = b-a
        s = np.clip(-(a*delta).sum(-1)/((delta**2).sum(-1)+1e-25),0,1)
        gap = np.linalg.norm(a+delta*s[...,None],axis=-1)
        gap[:,:,np.arange(D.N),np.arange(D.N)] = np.inf
        bound = np.minimum(bound,gap.min(-1))
        # If a close pair excludes the failed craft, its separation also counts.
        aa = D.baselines(peer)
        dd = D.baselines(curr)-aa
        z = np.clip(-(aa*dd).sum(-1)/((dd*dd).sum(-1)+1e-25),0,1)
        gaps = np.linalg.norm(aa+z[...,None]*dd,axis=-1)
        for l in range(D.N):
            bound[...,l] = np.minimum(bound[...,l],gaps[...,(D.I!=l)&(D.J!=l)].min(-1))
        peer,fail = curr,end
    return bound


if __name__=='__main__':
    rows = []
    starts = range(62000,62016)
    for model in ['long-survey11','long-survey22','long-survey33']:
        h = simulate(model,starts)[0]
        for delay in (0,90,180,360,3600):
            mins = delayed_loss(h,delay)
            print(model,delay,'failures',sum(mins.min((1,2))<100),'minimum',mins.min())
            for i,start in enumerate(starts):
                k,j = np.unravel_index(mins[i].argmin(),mins[i].shape)
                rows.append(dict(policy=model,start=start,delay_s=delay,failed=j+1,cut=k+1,
                                 min_m=mins[i,k,j],failed_cases=int((mins[i]<100).sum())))
    with (OUT/'all_response.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

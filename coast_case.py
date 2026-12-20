"""Reproduce a powered flight and two counterfactual post-burn coast arcs."""
import csv
import numpy as np
from evaluate import simulate
import dynamics as D
from guidance import loss_audit,frame


def branch(model,seed=60015,cut=67,dt=5):
    h,_,_ = simulate(model,[seed])
    y = h[0,cut]
    states = [y]
    for _ in range(1800//dt):
        y = D.propagate(y,np.zeros((D.N,3)),dt=dt)
        states.append(y)
    return np.stack(states)


def audit():
    for name in ['survey22','guard-survey22']:
        h,u,_ = simulate(name,[60015])
        for dt in [15,1]:
            a,b = loss_audit(h,dt)
            _,k,i = np.unravel_index(b.argmin(),b.shape)
            print(name,'sample',dt,'s, common',a.min(),'cut',a.argmin()+1,
                  'single',b.min(),'cut',k+1,'vehicle',i+1)
        coast = branch(name,dt=1)
        gap = D.norm(D.baselines(coast))[...,0]
        k,j = np.unravel_index(gap.argmin(),gap.shape)
        print('same cut 67, pair',D.I[j]+1,D.J[j]+1,'seconds after failure',k,'gap',gap[k,j])
        # Independently re-integrate both single-loss and common-loss cases
        # from the start without interpolating the nominal peer states.
        for cut,failed in [(60,2),(67,None)]:
            y = h[0,0]
            closest = np.inf
            for tick in range((cut+20)*90):
                cmd = u[0,min(tick//90,79)].copy()
                if tick>=cut*90:
                    if failed is None: cmd[:]=0
                    else: cmd[failed]=0
                z = D.propagate(y,cmd,dt=1)
                if tick>=cut*90: closest=min(closest,D.closest(y,z))
                y = z
            print('1 s replay from ignition, loss',failed,'cut',cut,'minimum',closest)


if __name__=='__main__':
    audit()

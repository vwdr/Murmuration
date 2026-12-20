"""Replay logged thrust commands with a 1 s inertial integrator from launch."""
import numpy as np
import dynamics as D
from evaluate import simulate


def replay(policy,start,cut,failed,delays):
    _,actions,_ = simulate(policy,[start])
    y = D.initial([start]*len(delays))
    minimum = np.full(len(delays),np.inf)
    for t in range(-90*cut,3601):
        if t>=0:
            minimum = np.minimum(minimum,np.linalg.norm(D.baselines(y),axis=-1).min(1))
        if t==3600:
            break
        j = cut+t//90
        u = np.zeros_like(y[...,:3])
        if j<D.STEPS:
            u[np.asarray(delays)>t] = actions[0,j]
        if t>=0:
            u[:,failed-1] = 0.
        y = D.propagate(y,u,1)
    return minimum


if __name__=='__main__':
    for seed,start,cut,craft in [(11,62002,1,7),(22,62003,1,1),(22,62004,60,1)]:
        print(seed,start,cut,craft,replay(f'long-survey{seed}',start,cut,craft,[0,90,180,360,3600]))

"""Validate the first-stage data boundary and summarize the per-vehicle updates."""
import numpy as np
from adaptive import BANK, CUT, update, measurements
from adaptive_study import OUT, RADIUS, write, D, observing


def audit():
    root = OUT/'held'
    seeds = range(73000,73128)
    rows = []
    with np.load(root/'static.npz') as ref:
        h,u = ref['h'],ref['u']
    for width in (1.,1.35):
        with np.load(root/f'adapt{width}.npz') as f:
            y,c,w = f['h'],f['u'],f['weights']
            count = f['count']
        np.testing.assert_array_equal(y[:,:CUT+1],h[:,:CUT+1])
        np.testing.assert_array_equal(c[:,:CUT],u[:,:CUT])
        # Independent replay of the information boundary without later positions.
        prefix = h[:,:CUT+1]
        vis = measurements(prefix,seeds,RADIUS,width)
        ww,n = update(prefix,u[:,:CUT],seeds,vis)
        np.testing.assert_allclose(ww,w,rtol=1e-10,atol=1e-12)
        np.testing.assert_array_equal(n,count)
        end = np.linalg.norm(y[:,-1,:,:3]-h[:,-1,:,:3],axis=-1)
        movement = (np.linalg.norm(c[:,CUT::4]-u[:,CUT::4],axis=-1)>1.e-6).mean(1)
        print(width,'packet range',n.min(),n.max(),'end displacement m',end.mean(),
              'mask disagreements',np.sum(observing(u)!=observing(c)),
              'mean weight on 1.3 width',w[...,1::2].sum(-1).mean())
        for i,seed in enumerate(seeds):
            for j in range(D.N):
                rows.append(dict(seed=seed,width=width,station=j+1,packets=n[i,j],
                                 end_m=end[i,j],changed=movement[i,j],
                                 **{f'r{r:g}_w{v:g}':w[i,j,k] for k,(r,v) in enumerate(BANK)}))
    write(root/'stations.csv',rows)


if __name__=='__main__':
    audit()

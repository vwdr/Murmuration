"""Held-out likelihood study for local science feedback. Run with --pilot first."""
import argparse
import csv
from pathlib import Path
import numpy as np
from adaptive import CUT, branch, measurements
from local_flock import fly, STRIDE, BUDGET
from local_study import observing, audit
from radius import GRID, coords, predict, fit
from joint import profile
import dynamics as D

OUT = Path('runs/adaptive')
RADIUS = .731
WIDTHS = np.linspace(.6,1.8,13)


def write(path,rows):
    with path.open('w') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def likelihood(h,observations):
    """Pool postflight only. Compress full and held-out data into profile scores.

    observations contains tuples (visibilities, mask). Multiple noise cases
    for the same trajectory share the expensive Fourier interpolation.
    """
    b = D.baselines(h)
    q = coords((b[:,1:]+b[:,:-1])*.5)
    scores = np.empty((len(observations),2,len(h),len(WIDTHS),len(GRID)))
    for i,w in enumerate(WIDTHS):
        for j,r in enumerate(GRID):
            v = predict(r,q,w)
            power = abs(v)**2
            for scenario,(obs,mask) in enumerate(observations):
                dot = (obs*v.conj()).real*mask
                norm = power*mask
                for part,start in enumerate((0,CUT)):
                    a = dot[:,start:].sum((1,2))
                    c = norm[:,start:].sum((1,2))
                    if (c<=0).any():
                        raise ValueError('No sky sensitivity')
                    scores[scenario,part,:,i,j] = np.maximum(a,0)**2/c
    return scores


def evaluate(scores):
    fixed,edge = fit(scores[...,4,:])
    r,w,bad = profile(scores,WIDTHS)
    return dict(joint_mas=1000*abs(r-RADIUS),fixed_mas=1000*abs(fixed-RADIUS),
                radius_as=r,width_fit=w,fixed_as=fixed,flag=bad.astype(int),
                fixed_flag=edge.astype(int))


def simulate(seeds,out):
    # No target parameter reaches the controller. Only noisy instrument data.
    for policy,mode in [('flock','fixed_flock'),('static','fixed_ensemble')]:
        h,u,_ = fly(mode,seeds)
        np.savez(out/f'{policy}.npz',h=h,u=u)
    for width in (1.,1.35):
        vis = measurements(h,seeds,RADIUS,width)
        a,c,weights,count = branch(h,u,seeds,vis)
        np.savez(out/f'adapt{width}.npz',h=a,u=c,weights=weights,count=count)


def study(pilot=False):
    seeds = range(72000,72004) if pilot else range(73000,73128)
    out = OUT/('pilot' if pilot else 'held')
    out.mkdir(parents=True,exist_ok=True)
    simulate(seeds,out)
    rows = []
    with np.load(out/'static.npz') as static:
        base = static['u']
    for case in ['flock','static','adapt1.35','adapt1.0']:
        with np.load(out/(case+'.npz')) as data:
            h,u = data['h'],data['u']
        fuel = (D.MASS-h[:,-1,:,6])*1000
        if fuel.max()>BUDGET*1000+1e-7:
            raise ValueError('Propellant cap violated')
        sep = audit(h,u)
        mask = observing(u)
        changed = (np.linalg.norm(u[:,CUT::STRIDE]-base[:,CUT::STRIDE],axis=-1)>1e-6).mean((1,2))
        inputs,meta = [],[]
        for width in (1.,1.35):
            if case.startswith('adapt') and case!='adapt'+str(width):
                continue
            vis = measurements(h,seeds,RADIUS,width)
            inputs.append((vis,mask))
            meta.append((width,'own'))
            if case!='flock':
                with np.load(out/f'adapt{width}.npz') as a:
                    common = observing(a['u']) & observing(base)
                inputs.append((vis,common))
                meta.append((width,'common'))
        print('scoring',case,'min m',sep.min(),'changed fraction',changed.mean(),flush=True)
        estimates = evaluate(likelihood(h,inputs))
        for i,(width,selection) in enumerate(meta):
            for j,part in enumerate(['all','held']):
                for k,seed in enumerate(seeds):
                    rows.append(dict(mode='adapt' if case.startswith('adapt') else case,seed=seed,
                                     width=width,mask=selection,period=part,min_m=sep[k],
                                     fuel_g=fuel[k].sum(),changed=changed[k],
                                     pairs=inputs[i][1][k,0 if j==0 else CUT:].sum(),
                                     **{name:array[i,j,k] for name,array in estimates.items()}))
        write(out/'fits.csv',rows)
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    study(p.parse_args().pilot)

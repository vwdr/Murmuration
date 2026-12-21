"""Matched flights from compact and original deployments, including survey safety."""
import numpy as np
import dynamics as D
import instrument as I
from adaptive import CUT
from adaptive_study import audit, observing, write
from evaluate_flock import score
from fisher_flight import survey
from network import scenarios
from planning_images import reconstruct, restored, observe
from planning_study import simulate, RADII_ARCSEC, WIDTH_SCALE, ROOT, CACHE
from planning_report import BOOTSTRAP_SEED, RESAMPLES

RELEASES = range(92000,92016)
PLANAR_SCALE = .45
CROSS_TRACK_M = 140.
SHORT_M = 250.


def deployment(seeds):
    """Scale orbital-plane offsets at release and stagger adjacent vehicles along Z."""
    initial = D.initial(seeds)
    initial[...,0] = D.R0+PLANAR_SCALE*(initial[...,0]-D.R0)
    initial[...,1] *= PLANAR_SCALE
    initial[...,2] += np.where(np.arange(D.N)%2,CROSS_TRACK_M,-CROSS_TRACK_M)
    return initial


def run():
    rows = []
    for radius in RADII_ARCSEC:
        truth = restored(I.lens(radius*I.ARC,WIDTH_SCALE))
        flights = []
        for label,initial in [('original',None),('compact',deployment(RELEASES))]:
            prefix = survey(RELEASES,radius,width=WIDTH_SCALE,initial_orbit=initial)
            batch = (*prefix[:5],*scenarios(RELEASES,False))
            states,commands,gains,_,metrics = simulate(batch,RELEASES,'one',False)
            orbit = np.concatenate([prefix[0][:,:CUT],states[...,:7]],axis=1)
            flights.append((orbit,commands,gains))
            gap = np.minimum(audit(prefix[0],prefix[1]),metrics['gap_m'])
            for i,seed in enumerate(RELEASES):
                uv,vis = observe(orbit[i],commands[i],gains[i],seed,radius)
                image = restored(reconstruct(uv,vis))
                if seed==RELEASES.start:
                    np.savez(CACHE/f'{radius}-{label}-deployment.npz',truth=truth,image=image)
                rows.append(dict(radius=radius,mode=label,start=seed,image_error=np.linalg.norm(image-truth),
                                 gap_m=gap[i],fuel_g=metrics['fuel_g'][i],pairs=len(uv),
                                 all_pairs=observing(commands[i:i+1]).sum(),
                                 short_fraction=(I.WAVE*np.linalg.norm(uv,axis=1)<SHORT_M).mean()))
            print(label,radius,'min gap',gap.min())
        orbit,commands,gains = (np.concatenate(a) for a in zip(*flights))
        fit,_,flags = score(orbit,commands,starts=RELEASES,target=radius,source_width=WIDTH_SCALE,voltage=gains)
        for i,row in enumerate(rows[-len(fit):]):
            row.update(mae_mas=1000*abs(fit[i]-radius).mean(),flags=flags[i].sum())
    write(ROOT/'deployment.csv',rows)
    idx = np.random.default_rng(BOOTSTRAP_SEED).integers(len(RELEASES),size=(RESAMPLES,len(RELEASES)))
    for metric in ('image_error','mae_mas','short_fraction','fuel_g','pairs','all_pairs','gap_m'):
        paired = np.array([row[metric] for row in rows]).reshape(2,2,-1).mean(0)
        delta = paired[1]-paired[0]
        print(metric,paired.mean(1),delta.mean(),np.quantile(delta[idx].mean(1),[.025,.975]))


if __name__=='__main__':
    run()

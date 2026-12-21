"""Paired uncertainty by release and sensitivity to the restoring beam."""
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
import instrument as I
from aperture_study import ROOT,CACHE,TARGETS,CUT,SPLIT,write
from aperture_choice import CONFIRM
from planning_images import observe,reconstruct,SUPPORT

BEAMS_ARCSEC = (0.,.05,.10,.20)
RESAMPLES, BOOT_SEED = 10000, 442
REPLAY_TOL = 1e-9


def normalize(sky,sigma_arcsec):
    crop = gaussian_filter(sky,sigma_arcsec*I.ARC/I.DX)[SUPPORT,SUPPORT]
    return crop/np.linalg.norm(crop)


def paired(label,contrast):
    rng = np.random.default_rng(BOOT_SEED)
    means = rng.choice(contrast,(RESAMPLES,len(contrast))).mean(1)
    lo,hi = np.quantile(means,[.025,.975])
    return dict(contrast=label,n=len(contrast),mean=contrast.mean(),lo=lo,hi=hi)


def run():
    with (ROOT/'trials.csv').open() as stream:
        trials = list(csv.DictReader(stream))

    def final(policy,key):
        return np.array([float(row[key]) for row in trials if row['leg']=='1'
                         and row['policy']==policy]).reshape(4,-1)

    contrasts = [paired(f'{a} minus {b} error',(final(a,'error')-final(b,'error')).mean(0))
                 for a,b in [('reward','clone'),('coverage','radial'),('joint','reward')]]
    stay_short,to_long,to_short,stay_long = final('reward','median_m')
    contrasts.extend([paired('01 minus 00 m',to_long-stay_short),
                      paired('10 minus 11 m',to_short-stay_long),
                      paired('11 minus 00 m',stay_long-stay_short)])
    with (ROOT/'choice_test.csv').open() as stream:
        held = list(csv.DictReader(stream))
    for target,(radius,width) in enumerate(TARGETS):
        truth = I.lens(radius*I.ARC,width)
        errors = np.empty((2,len(CONFIRM),len(BEAMS_ARCSEC)))
        for cue in range(2):
            with np.load(CACHE/f'choice-{cue}.npz') as flight:
                paths,commands,gains = (flight[key] for key in ('paths','commands','gains'))
            for j,seed in enumerate(CONFIRM):
                orbit = np.pad(paths[j,...,:7],((CUT,0),(0,0),(0,0)))
                image = reconstruct(*observe(orbit,commands[j],gains[j],seed,radius,width,
                                             slice(SPLIT-CUT,None)))
                errors[cue,j] = [np.linalg.norm(normalize(image,s)-normalize(truth,s))
                                 for s in BEAMS_ARCSEC]
        saved = [float(row['error']) for row in held if int(row['target'])==target]
        np.testing.assert_allclose(errors[:,:,2].ravel(),saved,rtol=0,atol=REPLAY_TOL)
        for sigma,contrast in zip(BEAMS_ARCSEC,(errors[1]-errors[0]).T,strict=True):
            contrasts.append(paired(f'{radius} arcsec long minus short at {sigma} arcsec',contrast))
    write(ROOT/'paired.csv',contrasts)
    for row in contrasts:
        print('{contrast}   {mean:.5f} [{lo:.5f}, {hi:.5f}]'.format(**row))


if __name__=='__main__':
    run()

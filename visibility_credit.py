"""Estimate individual maneuver credit from completed local visibility packets."""
from pathlib import Path
import numpy as np
import instrument as I
from adaptive import measurements,packets,CUT
from mixed_roles import TRAIN,TARGETS,fit,initial_cues,prepare
from risk_credit import ROOT as LABELS,REPLAY_TOL,predict
from bid_study import neighbors,elect

ROOT = Path('evidence/visibility')
CACHE = Path('runs/visibility')
POWER_DIM = 1
MIN_PACKETS = 2
SHUFFLE_SEED = 260
MODELS = ('position','history','signal')


def survey_batch(seeds,target):
    radius_arcsec,width = TARGETS[target]
    return prepare(seeds,radius_arcsec,False,width)


def summarize(baseline_m,vis_jy,valid):
    """Per telescope, return mean projected length, spread and noise-corrected power."""
    count = valid.sum((-1,-2))
    length_m = np.linalg.norm(baseline_m[...,:2],axis=-1)

    def average(values):
        return np.where(valid,values,0.).sum((-1,-2))/np.maximum(count,1)

    mean_m = average(length_m)
    scatter_m = np.sqrt(average((length_m-mean_m[...,None,None])**2))
    # Both quadratures have variance sigma². Clipping negative estimates would bias faint pairs.
    power_jy2 = average(abs(vis_jy)**2-2*I.SIGMA**2)
    summary = np.stack([mean_m,scatter_m,power_jy2],-1)
    if not np.isfinite(summary).all():
        raise ArithmeticError('Invalid local visibility packet')
    return summary,count


def inputs(batch,seeds,target,*,noise_seeds=None):
    survey,commands = batch[:2]
    radius_arcsec,width = TARGETS[target]
    vis_jy = measurements(survey,seeds if noise_seeds is None else noise_seeds,radius_arcsec,width)
    history,count = summarize(*packets(survey,commands,seeds,vis_jy))
    geometry = initial_cues(batch)
    return dict(position=geometry,history=np.concatenate([geometry,history[...,:-POWER_DIM]],-1),
                signal=np.concatenate([geometry,history],-1)),count


def train():
    ROOT.mkdir(parents=True,exist_ok=True)
    with np.load(LABELS/'training.npz') as archive:
        np.testing.assert_array_equal(archive['starts'],TRAIN)
        rewards = archive['gain'].mean(-1)
        geometry = archive['cues']
    for target in range(len(TARGETS)):
        batch = survey_batch(TRAIN,target)
        cues,count = inputs(batch,TRAIN,target)
        np.testing.assert_allclose(cues['position'],geometry,rtol=0,atol=REPLAY_TOL)
        if count.min()<MIN_PACKETS:
            raise ValueError('Insufficient training history')
        coefficients = {}
        for name in MODELS:
            center,scale,bias,slopes = fit(cues[name],rewards[...,target:target+1])
            coefficients.update({name+'_center':center,name+'_scale':scale,
                                 name+'_bias':bias,name+'_slopes':slopes})
        np.savez(ROOT/f'fit-{target}.npz',**coefficients)
        print('Target',target,'minimum packets',count.min(),'power slope',slopes[-1,0])


def predicted_gains(cues,target):
    forecasts = {}
    with np.load(ROOT/f'fit-{target}.npz') as model:
        for name,features in cues.items():
            key = 'signal' if name=='shuffled' else name
            coefficients = tuple(model[key+'_'+suffix] for suffix in ('center','scale','bias','slopes'))
            forecasts[name] = predict(features,coefficients)[...,0]
    return forecasts


def assign(batch,seeds,target,*,noise_seeds=None):
    cues,count = inputs(batch,seeds,target,noise_seeds=noise_seeds)
    survey,_,_,_,nav,links,_ = batch
    position = survey[:,-1].copy()
    position[...,:6] += nav[:,CUT]
    ids,_,heard,_ = neighbors(position,links[:,CUT])
    # Shuffle only the final scalar for a diagnostic intervention, never for onboard use.
    shuffled = cues['signal'].copy()
    for j,seed in enumerate(seeds):
        rng = np.random.default_rng([seed,SHUFFLE_SEED])
        shuffled[j,:,-1] = np.roll(shuffled[j,:,-1],rng.integers(1,shuffled.shape[1]))
    cues['shuffled'] = shuffled
    roles = {'short':np.zeros_like(count,bool)}
    for name,bids in predicted_gains(cues,target).items():
        bids = np.where(heard.any(-1)&(count>=MIN_PACKETS),bids,0.)
        roles[name] = elect(bids,ids,heard)
    return roles,count


if __name__=='__main__':
    train()

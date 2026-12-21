"""One round of local role bids after the common survey, with fixed steering weights."""
from pathlib import Path
import numpy as np
import dynamics as D
from network import neighbors
from aperture_audit import paired
from mixed_roles import (ROOT as MODEL, CUT, TARGETS, SURVEY_ARCSEC, SURVEY_WIDTH,
                         context, prepare, flight, measure, write, DRAW_COUNT)

ROOT = Path('evidence/bids')
CACHE = Path('runs/bids')
STARTS = np.arange(101000,101096)
BLOCK = 24
LOSS_SEED = 372
PRIORITY_SEED = 373
DELIVERY = .5
POLICIES = ('short','independent','exchange','random','partial','blackout')


def elect(bids,ids,received,priority=None):
    """Positive bids survive unless a higher-priority contender is heard. Low ID breaks ties."""
    if not np.isfinite(bids).all():
        raise ArithmeticError('Nonfinite predicted image gain')
    rank = bids if priority is None else priority
    rows = np.arange(len(bids))[:,None,None]
    other = rank[rows,ids]
    higher = (other>rank[...,None]) | ((other==rank[...,None]) & (ids<np.arange(D.N)[:,None]))
    veto = received & (bids[rows,ids]>0) & higher
    return (bids>0) & ~veto.any(-1)


def assignments(batch,seeds,target):
    survey,_,_,_,nav,links,_ = batch
    estimate = survey[:,-1].copy()
    estimate[...,:6] += nav[:,CUT]
    ids,_,heard,relative = neighbors(estimate,links[:,CUT])
    with np.load(MODEL/'credit.npz') as model:
        cues = (context(relative,heard)-model['center'])/model['scale']
        bids = cues@model['slopes'][:,target]+model['bias'][target]
    bids = np.where(heard.any(-1),bids,0.)
    priority = np.stack([np.random.default_rng([s,PRIORITY_SEED]).random(D.N) for s in seeds])
    delivery = np.stack([np.random.default_rng([s,LOSS_SEED]).random((D.N,D.K)) for s in seeds])
    # Only the bid packet is dropped. The preceding navigation packet stays fixed.
    roles = dict(short=np.zeros_like(bids,bool),independent=bids>0,
                 exchange=elect(bids,ids,heard),random=elect(bids,ids,heard,priority),
                 partial=elect(bids,ids,heard & (delivery<DELIVERY)),
                 blackout=elect(bids,ids,np.zeros_like(heard)))
    return bids,roles


def run():
    ROOT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    trials,contrasts = [],[]
    for target in range(len(TARGETS)):
        for offset in range(0,len(STARTS),BLOCK):
            seeds = STARTS[offset:offset+BLOCK]
            batch = prepare(seeds,SURVEY_ARCSEC,False,SURVEY_WIDTH)
            bids,roles = assignments(batch,seeds,target)
            # Equal release and role vector give identical commands, disturbances and noise.
            keys = np.concatenate([np.column_stack([seeds,roles[p]]) for p in POLICIES])
            unique,inverse = np.unique(keys,axis=0,return_inverse=True)
            releases = unique[:,0]
            indices = np.searchsorted(seeds,releases)
            paths,commands,gains,metrics = flight(tuple(field[indices] for field in batch),
                                                releases,unique[:,1:].astype(bool))
            scores = [measure(path,cmd,gain,seed,target,DRAW_COUNT)
                      for path,cmd,gain,seed in zip(paths,commands,gains,releases,strict=True)]
            for policy,lookup in zip(POLICIES,inverse.reshape(len(POLICIES),-1),strict=True):
                for j,index in enumerate(lookup):
                    error,rms_jy,count = scores[index]
                    chosen = roles[policy][j]
                    trials.append(dict(target=target,start=seeds[j],policy=policy,
                                       roles=''.join(chosen.astype(int).astype(str)),n_long=chosen.sum(),
                                       predicted_gain=bids[j,chosen].sum(),error=error,
                                       rms_mjy=1000*rms_jy,samples=count,gap_m=metrics['gap_m'][index],
                                       fuel_g=metrics['fuel_g'][index],guards=metrics['guards'][index]))
            print(target,seeds[0],len(unique),'distinct flights')
        errors = {}
        for policy in POLICIES:
            rows = sorted((r for r in trials if r['policy']==policy and r['target']==target),
                          key=lambda r:r['start'])
            np.testing.assert_array_equal([r['start'] for r in rows],STARTS)
            errors[policy] = np.array([r['error'] for r in rows])
            print(target,policy,errors[policy].mean(),sum(r['n_long'] for r in rows))
        np.testing.assert_array_equal(errors['independent'],errors['blackout'])
        for policy in ('short','independent','random','partial'):
            delta = errors['exchange']-errors[policy]
            contrasts.append(dict(**paired(f'{target} exchange minus {policy}',delta),
                                  improved=(delta<0).sum(),tied=(delta==0).sum(),worse=(delta>0).sum()))
    write(ROOT/'trials.csv',trials)
    write(ROOT/'paired.csv',contrasts)


if __name__=='__main__':
    run()

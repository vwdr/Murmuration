"""Paired role bids with a local uncertainty gate after one-hop negotiation."""
from itertools import combinations
import numpy as np
from bid_study import (assignments,elect,neighbors,CUT,prepare,SURVEY_ARCSEC,SURVEY_WIDTH,
                       TARGETS,flight,measure,DRAW_COUNT,write,paired)
from mixed_roles import initial_cues
from risk_credit import ROOT,forecast,PENALTY

STARTS = np.arange(103000,103096)
BLOCK = 24
POLICIES = ('short','original','repeated','cautious','uniform')
CONTRASTS = (('repeated','original'),('cautious','repeated'),('cautious','short'),
             ('cautious','uniform'),('cautious','original'))


def gate(winners,mean,spread):
    """A winner can decline a switch. Neighbors cannot observe that decision in this round."""
    if not np.isfinite(spread).all() or (spread<0).any():
        raise ArithmeticError('Invalid credit dispersion')
    return winners & (mean>PENALTY*spread)


def subsets(winners,count):
    """Enumerate the count-matched control over every subset of positive winners."""
    eligible = np.flatnonzero(winners)
    if count<0 or count>len(eligible):
        raise ValueError('Impossible control size')
    return [np.isin(np.arange(len(winners)),group) for group in combinations(eligible,count)]


def decide(batch,seeds,target):
    survey,_,_,_,nav,links,_ = batch
    estimate = survey[:,-1].copy()
    estimate[...,:6] += nav[:,CUT]
    ids,_,heard,_ = neighbors(estimate,links[:,CUT])
    _,original = assignments(batch,seeds,target)
    means,spreads = forecast(initial_cues(batch))
    mean = np.where(heard.any(-1),means[...,target],0.)
    spread = spreads[...,target]
    winners = elect(mean,ids,heard)
    return dict(short=np.zeros_like(winners),original=original['exchange'],repeated=winners,
                cautious=gate(winners,mean,spread)),mean,spread


def compare(batch,seeds,target):
    roles,mean,spread = decide(batch,seeds,target)
    plans = []
    for j in range(len(seeds)):
        for policy,chosen in roles.items():
            plans.append((j,policy,[chosen[j]]))
        plans.append((j,'uniform',subsets(roles['repeated'][j],roles['cautious'][j].sum())))
    trials = score_plans(batch,seeds,target,plans)
    bids = [dict(target=target,start=seeds[j],vehicle=v,gain=mean[j,v],spread=spread[j,v],
                 accepted=int(roles['cautious'][j,v])) for j,v in zip(*np.nonzero(roles['repeated']),strict=True)]
    return trials,bids


def score_plans(batch,seeds,target,plans):
    """Evaluate each release and role vector once, averaging any enumerated controls."""
    keys = [(j,*choice) for j,_,choices in plans for choice in choices]
    distinct,lookup = np.unique(keys,axis=0,return_inverse=True)
    indices = distinct[:,0]
    paths,commands,gains,metrics = flight(tuple(field[indices] for field in batch),
                                        seeds[indices],distinct[:,1:].astype(bool))
    scores = np.array([measure(path,cmd,gain,seed,target,DRAW_COUNT)[0]
                       for path,cmd,gain,seed in zip(paths,commands,gains,seeds[indices],strict=True)])
    print('Target',target,'start',seeds[0],'flights',len(scores))
    trials = []
    offset = 0
    for j,policy,choices in plans:
        picks = lookup.ravel()[offset:offset+len(choices)]
        offset += len(choices)
        trials.append(dict(target=target,start=seeds[j],policy=policy,n_long=choices[0].sum(),
                           alternatives=len(choices),error=scores[picks].mean(),
                           min_gap_m=metrics['gap_m'][picks].min(),fuel_g=metrics['fuel_g'][picks].mean(),
                           guards=metrics['guards'][picks].mean()))
    return trials


def run(starts=STARTS,targets=range(len(TARGETS)),destination=ROOT):
    destination.mkdir(parents=True,exist_ok=True)
    trials,bids,contrasts = [],[],[]
    for target in targets:
        for offset in range(0,len(starts),BLOCK):
            seeds = starts[offset:offset+BLOCK]
            batch = prepare(seeds,SURVEY_ARCSEC,False,SURVEY_WIDTH)
            scores,offers = compare(batch,seeds,target)
            trials.extend(scores)
            bids.extend(offers)
        errors = {}
        for policy in POLICIES:
            rows = [r for r in trials if r['target']==target and r['policy']==policy]
            np.testing.assert_array_equal([r['start'] for r in rows],starts)
            errors[policy] = np.array([r['error'] for r in rows])
            print(target,policy,errors[policy].mean(),sum(r['n_long'] for r in rows))
        for first,second in CONTRASTS:
            delta = errors[first]-errors[second]
            contrasts.append(dict(**paired(f'{target} {first} minus {second}',delta),
                                  better=(delta<0).sum(),worse=(delta>0).sum()))
    write(destination/'trials.csv',trials)
    write(destination/'bids.csv',bids)
    write(destination/'paired.csv',contrasts)


if __name__=='__main__':
    run()

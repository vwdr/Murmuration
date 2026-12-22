"""Require a stable local bid sign across alternating completed integrations."""
import numpy as np
from visibility_credit import (ROOT,TARGETS,survey_batch,measurements,packets,summarize,
                               initial_cues,predicted_gains,neighbors,CUT,elect,MIN_PACKETS)
from visibility_repeat import SURVEY_OFFSET
from risk_study import score_plans,BLOCK,write,paired

CONFIRM = np.arange(107000,107096)
POLICIES = ('short','history','signal','consensus')


def stable_bid(full,first,second,fallback):
    consistent = ((first>0)==(full>0)) & ((second>0)==(full>0))
    return np.where(consistent,full,fallback)


def decide(batch,seeds,target,noise_seeds):
    survey,commands,_,_,nav,links,_ = batch
    vis = measurements(survey,noise_seeds,*TARGETS[target])
    baselines,local,valid = packets(survey,commands,seeds,vis)
    summary,count = summarize(baselines,local,valid)
    geometry = np.concatenate([initial_cues(batch),summary[...,:2]],-1)
    cues = dict(history=geometry,signal=np.concatenate([geometry,summary[...,2:]],-1))
    bids = predicted_gains(cues,target)
    # Alternate quiet integrations within each vehicle. Both halves span the survey.
    parity = np.cumsum(valid.any(-1),axis=-1)%2
    halves = []
    for phase in range(2):
        partial,n = summarize(baselines,local,valid & (parity[...,None]==phase))
        signals = np.concatenate([geometry,partial[...,2:]],-1)
        half = predicted_gains({'signal':signals},target)['signal']
        halves.append(np.where(n>=MIN_PACKETS,half,np.nan))
    stable = stable_bid(bids['signal'],*halves,bids['history'])
    bids['consensus'] = np.where(np.isfinite(halves).all(0),stable,bids['history'])
    estimate = survey[:,-1].copy()
    estimate[...,:6] += nav[:,CUT]
    ids,_,heard,_ = neighbors(estimate,links[:,CUT])
    roles = {'short':np.zeros_like(count,bool)}
    for policy,credit in bids.items():
        roles[policy] = elect(np.where(heard.any(-1)&(count>=MIN_PACKETS),credit,0.),ids,heard)
    return roles


def run():
    trials,contrasts = [],[]
    for target in range(len(TARGETS)):
        for offset in range(0,len(CONFIRM),BLOCK):
            seeds = CONFIRM[offset:offset+BLOCK]
            batch = survey_batch(seeds,target)
            roles = decide(batch,seeds,target,seeds)
            noisy = decide(batch,seeds,target,seeds+SURVEY_OFFSET)
            plans = [(j,p,[roles[p][j]]) for j in range(len(seeds)) for p in POLICIES]
            scores = score_plans(batch,seeds,target,plans)
            for row,(j,policy,_) in zip(scores,plans,strict=True):
                row['flips'] = (roles[policy][j]!=noisy[policy][j]).sum()
            trials.extend(scores)
        errors = {}
        for policy in POLICIES:
            rows = [r for r in trials if r['target']==target and r['policy']==policy]
            np.testing.assert_array_equal([r['start'] for r in rows],CONFIRM)
            errors[policy] = np.array([r['error'] for r in rows])
            print(target,policy,errors[policy].mean(),'changes',sum(r['flips']>0 for r in rows))
        for control in ('short','history','signal'):
            contrasts.append(paired(f'{target} consensus minus {control}',errors['consensus']-errors[control]))
    write(ROOT/'consensus.csv',trials)
    write(ROOT/'consensus_paired.csv',contrasts)


if __name__=='__main__':
    run()

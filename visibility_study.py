"""Held-out imaging with current geometry, past geometry and local visibility power."""
import numpy as np
from risk_study import BLOCK,score_plans,write,paired
from visibility_credit import ROOT,TARGETS,assign,survey_batch

STARTS = np.arange(105000,105096)
POLICIES = ('short','position','history','signal','shuffled')


def run():
    trials,contrasts = [],[]
    for target in range(len(TARGETS)):
        for offset in range(0,len(STARTS),BLOCK):
            seeds = STARTS[offset:offset+BLOCK]
            batch = survey_batch(seeds,target)
            roles,count = assign(batch,seeds,target)
            plans = [(j,p,[roles[p][j]]) for j in range(len(seeds)) for p in POLICIES]
            scores = score_plans(batch,seeds,target,plans)
            for row,(j,policy,_) in zip(scores,plans,strict=True):
                row['roles'] = ''.join(roles[policy][j].astype(int).astype(str))
                row['min_packets'] = count[j].min()
            trials.extend(scores)
        errors = {}
        for policy in POLICIES:
            rows = [r for r in trials if r['target']==target and r['policy']==policy]
            np.testing.assert_array_equal([r['start'] for r in rows],STARTS)
            errors[policy] = np.array([r['error'] for r in rows])
            print(target,policy,errors[policy].mean(),sum(r['n_long'] for r in rows))
        for policy in ('short','position','history','shuffled'):
            delta = errors['signal']-errors[policy]
            contrasts.append(dict(**paired(f'{target} signal minus {policy}',delta),
                                  better=(delta<0).sum(),worse=(delta>0).sum()))
    write(ROOT/'trials.csv',trials)
    write(ROOT/'paired.csv',contrasts)


if __name__=='__main__':
    run()

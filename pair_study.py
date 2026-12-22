"""Compare local pair credit with pooled and misassigned powers on matched releases."""
import numpy as np
from pair_credit import ROOT,TARGETS,survey_batch,assign
from risk_study import BLOCK,score_plans,paired,write
from visibility_repeat import SURVEY_OFFSET

STARTS = np.arange(109000,109096)
POLICIES = ('short','signal','aligned','scrambled')


def run(starts=STARTS,*,augmented=False):
    candidate = "augmented" if augmented else "aligned"
    policies = (*POLICIES[:3],candidate) if augmented else POLICIES
    trials,contrasts = [],[]
    for target in range(len(TARGETS)):
        for offset in range(0,len(starts),BLOCK):
            seeds = starts[offset:offset+BLOCK]
            batch = survey_batch(seeds,target)
            roles = assign(batch,seeds,target,augmented=augmented)
            repeat = assign(batch,seeds,target,seeds+SURVEY_OFFSET,augmented=augmented)
            plans = [(j,p,[roles[p][j]]) for j in range(len(seeds)) for p in policies]
            scores = score_plans(batch,seeds,target,plans)
            for row,(j,policy,_) in zip(scores,plans,strict=True):
                row['roles'] = ''.join(roles[policy][j].astype(int).astype(str))
                row['flips'] = (roles[policy][j]!=repeat[policy][j]).sum()
            trials.extend(scores)
        errors = {}
        for policy in policies:
            rows = [r for r in trials if r['target']==target and r['policy']==policy]
            np.testing.assert_array_equal([r['start'] for r in rows],starts)
            errors[policy] = np.array([r['error'] for r in rows])
            print(target,policy,errors[policy].mean(),'long',sum(r['n_long'] for r in rows),
                  'changed',sum(r['flips']>0 for r in rows))
        for control in (p for p in policies if p!=candidate):
            delta = errors[candidate]-errors[control]
            contrasts.append(dict(**paired(f'{target} {candidate} minus {control}',delta),
                                  better=(delta<0).sum(),worse=(delta>0).sum()))
    write(ROOT/('repeat.csv' if augmented else 'trials.csv'),trials)
    write(ROOT/('repeat_paired.csv' if augmented else 'paired.csv'),contrasts)


if __name__=='__main__':
    run()

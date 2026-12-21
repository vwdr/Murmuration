"""Recheck approved and rejected bids on fixed flight paths under new measurement noise."""
import csv
import numpy as np
from risk_study import (ROOT, STARTS, TARGETS, SURVEY_ARCSEC, SURVEY_WIDTH, prepare,
                        decide, flight, measure, DRAW_COUNT, write, paired)

REPEAT_DRAWS = 6
REPLAY_TOL = 1e-9


def run():
    with (ROOT/'trials.csv').open() as stream:
        errors = {(int(r['target']),int(r['start']),r['policy']):float(r['error'])
                  for r in csv.DictReader(stream)}
    batch = prepare(STARTS,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    rows = []
    for target in range(len(TARGETS)):
        roles,_,_ = decide(batch,STARTS,target)
        active = np.flatnonzero(roles['repeated'].any(1))
        seeds = STARTS[active]
        repeated = {}
        for policy in ('short','repeated','cautious'):
            paths,commands,gains,_ = flight(tuple(field[active] for field in batch),seeds,roles[policy][active])
            scores = np.zeros(len(STARTS))
            for j,seed in enumerate(seeds):
                args = paths[j],commands[j],gains[j],seed,target
                initial = measure(*args,DRAW_COUNT)[0]
                np.testing.assert_allclose(initial,errors[target,seed,policy],atol=REPLAY_TOL,rtol=0)
                scores[active[j]] = measure(*args,REPEAT_DRAWS,first_draw=DRAW_COUNT)[0]
            repeated[policy] = scores
        for policy in ('short','repeated'):
            delta = repeated['cautious']-repeated[policy]
            print(target,paired('cautious minus '+policy,delta))
            for j,seed in enumerate(STARTS):
                initial = errors[target,seed,'cautious']-errors[target,seed,policy]
                rows.append(dict(target=target,start=seed,baseline=policy,initial=initial,repeat=delta[j]))
    write(ROOT/'repeat.csv',rows)


if __name__=='__main__':
    run()

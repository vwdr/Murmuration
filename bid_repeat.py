"""Hold geometry fixed and rescore every veto on three previously unused noise draws."""
import csv
import numpy as np
from bid_study import (ROOT, STARTS, TARGETS, SURVEY_ARCSEC, SURVEY_WIDTH,
                       DRAW_COUNT, assignments, prepare, flight, measure, write)
from aperture_audit import paired

FIRST_DRAW = DRAW_COUNT
EXAMPLE = 101022


def run():
    with (ROOT/'trials.csv').open() as stream:
        original = {(int(r['target']),int(r['start']),r['policy']):float(r['error'])
                    for r in csv.DictReader(stream)}
    batch = prepare(STARTS,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    trials = []
    for target in range(len(TARGETS)):
        _,roles = assignments(batch,STARTS,target)
        changed = np.flatnonzero((roles['independent']!=roles['exchange']).any(1))
        seeds = STARTS[changed]
        errors = {}
        for policy in ('independent','exchange'):
            paths,commands,gains,_ = flight(tuple(field[changed] for field in batch),seeds,
                                            roles[policy][changed])
            errors[policy] = np.array([measure(paths[j],commands[j],gains[j],seed,target,
                                               DRAW_COUNT,first_draw=FIRST_DRAW)[0]
                                       for j,seed in enumerate(seeds)])
        delta = np.zeros(len(STARTS))
        delta[changed] = errors['exchange']-errors['independent']
        print(target,paired('repeat exchange minus independent',delta))
        for index,seed in zip(changed,seeds,strict=True):
            initial = original[target,seed,'exchange']-original[target,seed,'independent']
            trials.append(dict(target=target,start=seed,initial=initial,repeat=delta[index]))
    write(ROOT/'repeat.csv',trials)
    count = 3
    choices = np.zeros((count,roles['short'].shape[1]),bool)
    choices[1,0] = choices[2,1] = True
    seeds = [EXAMPLE]*count
    paths,commands,gains,_ = flight(prepare(seeds,SURVEY_ARCSEC,False,SURVEY_WIDTH),seeds,choices)
    scores = np.array([measure(paths[j],commands[j],gains[j],EXAMPLE,0,DRAW_COUNT,
                               first_draw=FIRST_DRAW)[0] for j in range(count)])
    print(EXAMPLE,'repeat gain for vehicles 0 and 1',scores[0]-scores[1:])


if __name__=='__main__':
    run()

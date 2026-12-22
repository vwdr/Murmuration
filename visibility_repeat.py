"""Separate survey decision sensitivity from post-decision reconstruction noise."""
import csv
import numpy as np
from aperture_audit import paired
from mixed_roles import DRAW_COUNT,flight,measure,write
from visibility_study import ROOT,STARTS,TARGETS,survey_batch,assign

SURVEY_OFFSET = 700000
REPEAT_DRAWS = 6


def run():
    with (ROOT/'trials.csv').open() as stream:
        original = {(int(r['target']),int(r['start']),r['policy']):r for r in csv.DictReader(stream)}
    trials = []
    for target in range(len(TARGETS)):
        batch = survey_batch(STARTS,target)
        roles,_ = assign(batch,STARTS,target)
        noisy,_ = assign(batch,STARTS,target,noise_seeds=STARTS+SURVEY_OFFSET)
        np.testing.assert_array_equal(roles['history'],noisy['history'])
        flips = (roles['signal']!=noisy['signal']).sum(1)
        changed = np.flatnonzero((roles['signal']!=roles['history']).any(1))
        delta = np.zeros(len(STARTS))
        for policy,sign in [('signal',1),('history',-1)]:
            for j,seed in enumerate(STARTS):
                mask = ''.join(roles[policy][j].astype(int).astype(str))
                if mask!=original[target,seed,policy]['roles']:
                    raise AssertionError('Decision mismatch on replay')
            paths,commands,gains,_ = flight(tuple(field[changed] for field in batch),
                                            STARTS[changed],roles[policy][changed])
            for index,j in enumerate(changed):
                delta[j] += sign*measure(paths[index],commands[index],gains[index],
                                         STARTS[j],target,REPEAT_DRAWS,first_draw=DRAW_COUNT)[0]
        print(target,'different survey decisions',np.count_nonzero(flips),'of',len(STARTS))
        print(paired('repeat signal minus history',delta))
        for j,seed in enumerate(STARTS):
            initial = float(original[target,seed,'signal']['error'])-float(original[target,seed,'history']['error'])
            trials.append(dict(target=target,start=seed,initial=initial,repeat=delta[j],
                               survey_flips=flips[j]))
    write(ROOT/'repeat.csv',trials)


if __name__=='__main__':
    run()

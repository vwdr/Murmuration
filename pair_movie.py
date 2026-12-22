"""Replay the largest loss from adding pair-level power to the pooled model."""
import csv
import numpy as np
from mixed_roles import flight,measure,DRAW_COUNT
from bid_movie import replay_roles
from pair_credit import ROOT,CACHE,TARGETS,survey_batch,assign
from pair_study import STARTS

LABELS = ('Truth','All short','Pair power','Pooled power')
POLICIES = ('short','aligned','signal')
REPEAT_DRAWS = 6


def render():
    with (ROOT/'trials.csv').open() as stream:
        errors = {(int(row['target']),int(row['start']),row['policy']):float(row['error'])
                  for row in csv.DictReader(stream)}
    target,seed = max(((t,s) for t in range(len(TARGETS)) for s in STARTS),
                      key=lambda pair:errors[*pair,'aligned']-errors[*pair,'signal'])
    print('Release',seed,'target',target)
    batch = survey_batch([seed],target)
    roles = assign(batch,[seed],target)
    selected = np.concatenate([roles[p] for p in POLICIES])
    paths,commands,gains,_ = flight(tuple(np.repeat(field,len(POLICIES),axis=0) for field in batch),
                                    [seed]*len(POLICIES),selected)
    for j,policy in enumerate(POLICIES):
        print('Repeat',policy,measure(paths[j],commands[j],gains[j],seed,target,
                                      REPEAT_DRAWS,first_draw=DRAW_COUNT)[0])
    CACHE.mkdir(exist_ok=True,parents=True)
    replay_roles(batch,roles,target,seed,errors,POLICIES,LABELS,'Pair power',
                 CACHE/'Murmuration-Pairs.mp4',ROOT/'Pairs')


if __name__=='__main__':
    render()

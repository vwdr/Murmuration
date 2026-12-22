"""Replay the largest image error increase from adding local power to baseline history."""
import csv
from bid_movie import replay_roles
from visibility_credit import ROOT,CACHE,TARGETS,survey_batch,assign
from visibility_study import STARTS

LABELS = ('Truth','All short','Local power','History only')
POLICIES = ('short','signal','history')


def render():
    with (ROOT/'trials.csv').open() as stream:
        errors = {(int(row['target']),int(row['start']),row['policy']):float(row['error'])
                  for row in csv.DictReader(stream)}
    target,seed = max(((t,s) for t in range(len(TARGETS)) for s in STARTS),
                      key=lambda pair:errors[*pair,'signal']-errors[*pair,'history'])
    print('Release',seed,'target',target)
    batch = survey_batch([seed],target)
    roles,_ = assign(batch,[seed],target)
    CACHE.mkdir(exist_ok=True,parents=True)
    replay_roles(batch,roles,target,seed,errors,POLICIES,LABELS,'Local power',
                 CACHE/'Murmuration-Visibility.mp4',ROOT/'Visibility')


if __name__=='__main__':
    render()

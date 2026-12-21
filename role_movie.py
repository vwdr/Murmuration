"""Replay the largest three-draw loss against the all-short policy."""
import csv
import numpy as np
from mixed_roles import CACHE,ROOT,TEST,TARGETS,measure,observing,SPLIT,CUT,sky
from planning_images import observe
from planning_movie import replay

LABELS = ('Truth','All short','Local roles','Shuffled roles')
ERROR_TOL = 1e-9


def render():
    with (ROOT/'trials.csv').open() as stream:
        errors = {(int(row['target']),int(row['start']),row['policy']):float(row['error'])
                  for row in csv.DictReader(stream)}
    target,seed = max(((t,s) for t in range(len(TARGETS)) for s in TEST),
                      key=lambda pair:errors[*pair,'local']-errors[*pair,'short'])
    j = np.flatnonzero(TEST==seed)[0]
    print('Release',seed,'target',target)
    paths,spectra,counts,expected = [],[],[],[]
    for policy in ('short','local','shuffled'):
        with np.load(CACHE/f'{target}-{policy}.npz') as flight:
            path,commands,gains,roles = (flight[key][j] for key in ('paths','commands','gains','roles'))
        print(policy,'long vehicle IDs',np.flatnonzero(roles))
        if policy=='local':
            n_long = int(roles.sum())
        paths.append(path)
        expected.append(measure(path,commands,gains,seed,target,1)[0])
        orbit = np.pad(path[...,:7],((CUT,0),(0,0),(0,0)))
        spectra.append(observe(orbit,commands,gains,seed,*TARGETS[target],slice(SPLIT-CUT,None)))
        samples = observing(commands[None])[0,CUT:].sum(-1)
        samples[:SPLIT-CUT] = 0
        counts.append(samples.cumsum())

    truth = sky(target)[0]

    def verify(index,estimate):
        np.testing.assert_allclose(np.linalg.norm(estimate-truth),expected[index],rtol=0,atol=ERROR_TOL)

    paths = np.stack(paths)
    replay(paths,paths[...,7:11],np.stack(counts),spectra,truth,verify,LABELS,seed,
           f'{n_long} long / {len(roles)-n_long} short',CACHE/'Murmuration-Roles.mp4',ROOT/'Roles')


if __name__=='__main__':
    render()

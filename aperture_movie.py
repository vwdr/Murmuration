"""Replay the largest paired long-band loss for the small source."""
import csv
import numpy as np
import instrument as I
from aperture_choice import CONFIRM
from aperture_study import CACHE,ROOT,TARGETS,CUT,SPLIT,observing
from planning_movie import replay
from planning_images import observe,restored

LABELS = ('Truth','Short band','Long band','Long band · dirty')
MAP_TOL = 1e-9


def render():
    with (ROOT/'choice_test.csv').open() as stream:
        errors = np.array([float(row['error']) for row in csv.DictReader(stream)
                           if row['target']=='1']).reshape(2,-1)
    index = (errors[1]-errors[0]).argmax()
    seed = CONFIRM[index]
    radius,width = TARGETS[1]
    truth = restored(I.lens(radius*I.ARC,width))
    paths,spectra,counts = [],[],[]
    for cue in range(2):
        with np.load(CACHE/f'choice-{cue}.npz') as flight:
            path,commands,gains = (flight[key][index] for key in ('paths','commands','gains'))
        paths.append(path)
        orbit = np.pad(path[...,:7],((CUT,0),(0,0),(0,0)))
        spectra.append(observe(orbit,commands,gains,seed,radius,width,slice(SPLIT-CUT,None)))
        samples = observing(commands[None])[0,CUT:].sum(-1)
        samples[:SPLIT-CUT] = 0
        counts.append(samples.cumsum())

    def verify(j,estimate):
        np.testing.assert_allclose(np.linalg.norm(estimate-truth),errors[j,index],rtol=0,atol=MAP_TOL)

    paths = np.stack(paths)
    replay(paths,paths[...,7:11],np.stack(counts),spectra,truth,verify,LABELS,seed,
           'Long band',CACHE/'Reversal.mp4',ROOT/'Reversal')


if __name__=='__main__':
    render()

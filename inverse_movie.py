"""Replay the worst nominal CLEAN trial in the initial study."""
import csv
import numpy as np
import instrument as I
from imaging_audit import CUT, SPLIT, observing, REPLAY_TOL
from imaging_solver import operator
from inverse_bench import clean, fit, observe
from inverse_flights import track, ROOT, CACHE
from planning_images import restored
from planning_movie import replay

LABELS = ('Truth','Ridge + flux','Entropy + flux','CLEAN')


def render():
    with (ROOT/'trials.csv').open() as stream:
        worst = max((r for r in csv.DictReader(stream) if r['method']=='clean'
                     and float(r['scale'])==1),key=lambda r:float(r['error']))
    seed,layout,target,draw = int(worst['seed']),worst['layout'],int(worst['target']),int(worst['draw'])
    path,commands,_ = track(seed,layout)
    uv,sky,signal,noise,phot = observe(seed,layout,target)
    vis = signal[draw]+noise[draw]
    truth = restored(sky)
    counts = observing(commands[None])[0,CUT:].sum(-1)
    counts[:SPLIT-CUT] = 0
    assert counts.sum()==len(vis)
    solvers = (lambda u,v: fit(operator(u),v,I.SIGMA,phot[draw]),
               lambda u,v: fit(operator(u),v,I.SIGMA,phot[draw],None),
               lambda u,v: clean(u,v,I.SIGMA)[0])
    maps = [restored(s(uv,vis)) for s in solvers]
    np.testing.assert_allclose(np.linalg.norm(maps[-1]-truth),float(worst['error']),rtol=0,atol=REPLAY_TOL)
    print(seed,layout,target,draw,'L2',np.linalg.norm(maps-truth,axis=(1,2)))

    def verify(index,image):
        np.testing.assert_allclose(image,maps[index],atol=REPLAY_TOL,rtol=0)

    paths = np.stack([path]*3)
    replay(paths,paths[...,7:11],np.stack([counts.cumsum()]*3),[(uv,vis)]*3,truth,verify,
           LABELS,seed,'Short band',CACHE/'Murmuration-Inverse.mp4',ROOT/'Inverse',reconstructors=solvers)


if __name__=='__main__':
    render()

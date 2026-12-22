"""Replay one held-out compact binary with common smoothing of component models."""
import numpy as np
import instrument as I
from imaging_audit import CUT, SPLIT, observing, REPLAY_TOL
from imaging_solver import operator
from inverse_bench import fit, clean
from inverse_flights import track
from planning_images import restored
from planning_movie import replay
from reliability import ROOT, CACHE, conditions
from reliability_transfer import TEST
from scale_clean import geometry, deconvolve

SEED = TEST[0]
LIMIT = .21
LAYOUT = 'compact'
LABELS = ('Truth','Ridge + flux','Point model','Multiscale model')


def render():
    path,commands,_ = track(SEED,LAYOUT)
    _,_,uv,vis,phot,sky,_ = next(c for c in conditions(SEED,LAYOUT) if c[0]=='binary' and c[1])
    counts = observing(commands[None])[0,CUT:].sum(-1)
    counts[:SPLIT-CUT] = 0
    assert counts.sum()==len(vis)
    solvers = (lambda u,v: fit(operator(u),v,I.SIGMA,phot),
               lambda u,v: clean(u,v,I.SIGMA,phot)[0],
               lambda u,v: deconvolve(geometry(u),v,phot)[0])
    maps = [restored(s(uv,vis)) for s in solvers]
    with np.load(CACHE/f'{SEED}-{LAYOUT}-binary-1.npz') as saved:
        np.testing.assert_allclose(maps[0],saved['estimate']/np.linalg.norm(saved['estimate']),
                                   atol=REPLAY_TOL,rtol=0)

    def verify(index,image):
        np.testing.assert_allclose(image,maps[index],atol=REPLAY_TOL,rtol=0)

    print('Normalized maxima', [m.max() for m in [restored(sky),*maps]])
    for end in np.unique(counts.cumsum())[1:]:
        for solver in solvers:
            assert restored(solver(uv[:end],vis[:end])).max()<=LIMIT
    assert restored(sky).max()<=LIMIT
    paths = np.stack([path]*3)
    replay(paths,paths[...,7:11],np.stack([counts.cumsum()]*3),[(uv,vis)]*3,restored(sky),verify,
           LABELS,SEED,'Short band',CACHE/'Murmuration-Binary.mp4',ROOT/'Binary',reconstructors=solvers,limit=LIMIT)


if __name__=='__main__':
    render()

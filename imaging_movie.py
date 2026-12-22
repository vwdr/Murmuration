"""Replay the largest legacy flux error on the short program, using draw zero."""
import csv
import numpy as np
import instrument as I
from imaging_audit import ROOT,CACHE,HELD,CUT,SPLIT,observing,sky,frozen,exposures,source,REPLAY_TOL
from imaging_solver import solve,operator
from imaging_validation import SELECTED
from planning_images import reconstruct,restored
from planning_movie import replay

LABELS = ('Truth','No noise · 0.01','Noisy · 0.01','Noisy · 1.00')


def stronger(uv,vis):
    return next(solve(operator(uv),vis[None],SELECTED))


def render():
    with (ROOT/'inverse.csv').open() as stream:
        worst = max((r for r in csv.DictReader(stream) if r['policy']=='short' and
                     r['penalty']=='legacy' and r['integrated']=='0'),key=lambda r:float(r['abs_flux_jy']))
    seed,target = int(worst['start']),int(worst['target'])
    assert seed in HELD
    path,commands,gains = frozen(seed,'short')
    samples,gain,phase,noise = exposures(path,commands,gains,seed)
    uv = samples[1]/I.WAVE
    clean = gain*source(samples,target)
    full = phase[0]*clean+noise[0]
    spectra = [(uv,clean),(uv,full),(uv,full)]
    counts = observing(commands[None])[0,CUT:].sum(-1)
    counts[:SPLIT-CUT] = 0
    solvers = (reconstruct,reconstruct,stronger)
    maps = [solver(*observations) for solver,observations in zip(solvers,spectra,strict=True)]
    print('Release',seed,'target',target,'fluxes (Jy)',[float(m.sum()) for m in maps])
    truth = sky(target)[0]
    np.testing.assert_allclose(np.linalg.norm(restored(maps[0])-truth),float(worst['clean']),
                               atol=REPLAY_TOL,rtol=0)

    def verify(index,image):
        np.testing.assert_allclose(image,restored(maps[index]),atol=REPLAY_TOL,rtol=0)

    paths = np.stack([path]*3)
    replay(paths,paths[...,7:11],np.stack([counts.cumsum()]*3),spectra,truth,verify,
           LABELS,seed,'Short band',CACHE/'Murmuration-Imaging.mp4',ROOT/'Imaging',
           reconstructors=solvers)


if __name__=='__main__':
    render()

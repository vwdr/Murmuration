"""Show a constructed ambiguity on the flight with the strongest alternate response."""
import numpy as np
import instrument as I
from imaging_audit import CUT, SPLIT, observing, exposures, REPLAY_TOL
from imaging_solver import operator
from inverse_bench import fit, predict
from inverse_flights import track
from planning_images import restored
from planning_movie import replay
from reliability import FLUX_JY
from missing_entropy import ROOT, CACHE
from missing_modes import responses, NULL_TOL_JY

SEED = 115005
LAYOUT = 'original'
LABELS = ('Sky A','Sky B','Entropy · A','Entropy · B')
LIMIT = .12


def reconstruct(uv,vis):
    return fit(operator(uv),vis,I.SIGMA,FLUX_JY,None)


def render():
    path,commands,gains = track(SEED,LAYOUT)
    counts = observing(commands[None])[0,CUT:].sum(-1)
    counts[:SPLIT-CUT] = 0
    uv = exposures(path,commands,gains,SEED)[0][1]/I.WAVE
    basis = responses(SEED,LAYOUT)
    with np.load(CACHE/f'null-{SEED}-{LAYOUT}.npz') as pair:
        left,right = pair['left'],pair['right']
    a,b = (sum(g*predict(f,image) for g,f in basis) for image in (left,right))
    np.testing.assert_allclose(a,b,atol=NULL_TOL_JY,rtol=0)
    assert counts.sum()==len(a)
    print('max visibility difference Jy',abs(a-b).max())
    maps = [restored(right),restored(reconstruct(uv,a)),restored(reconstruct(uv,b))]
    assert max(restored(left).max(),maps[0].max())<LIMIT
    for end in np.unique(counts.cumsum())[1:]:
        fits = [restored(reconstruct(uv[:end],v[:end])) for v in (a,b)]
        assert np.max(fits)<LIMIT
        np.testing.assert_allclose(*fits,atol=REPLAY_TOL,rtol=0)

    def verify(index,image):
        np.testing.assert_allclose(image,maps[index],atol=REPLAY_TOL,rtol=0)

    paths = np.stack([path]*3)
    replay(paths,paths[...,7:11],np.stack([counts.cumsum()]*3),[(uv,b),(uv,a),(uv,b)],
           restored(left),verify,LABELS,SEED,'Short band',CACHE/'Murmuration-Ambiguity.mp4',
           ROOT/'Ambiguity',reconstructors=(lambda u,v:right,reconstruct,reconstruct),limit=LIMIT)


if __name__=='__main__':
    render()

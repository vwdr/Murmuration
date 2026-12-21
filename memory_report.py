"""Matched contrasts on whole releases, with all profile flags retained."""
import csv
import numpy as np
from memory_study import SKIES, STARTS, MODES, ROOT, CACHE, observing, write, CUT


def report():
    with open(ROOT/'trials.csv') as f:
        rows = list(csv.DictReader(f))
    assert [(float(r['target']), r['mode'], int(r['start'])) for r in rows]==[
        (s, m, i) for s in SKIES for m in MODES for i in STARTS]
    shape = (len(SKIES), len(MODES), len(STARTS))

    def read(key):
        return np.array([float(r[key]) for r in rows]).reshape(shape)

    error = read('mae_mas')
    cells = read('cells')
    with np.load(CACHE/'trajectories.npz') as f:
        counts = observing(f['u'])[:, CUT:].sum((1, 2)).reshape(shape)
    print('gap', read('gap_m').min(), 'fleet g', read('fuel_g').min(), read('fuel_g').max(),
          'pairs per flight', read('pairs').min(), read('pairs').max(),
          'held pairs', counts.min(), counts.max())
    for j, mode in enumerate(MODES):
        print(mode, 'MAE', error[:, j].mean(), error[:, j].mean(1),
              'flags', read('flags')[:, j].sum(), 'cells', cells[:, j].mean())
    idx = np.random.default_rng(849).integers(len(STARTS), size=(20000, len(STARTS)))
    contrasts = []
    for metric, data in [('mas', error), ('cells', cells)]:
        for key in ('raw','frozen','rotated'):
            diff = data[:, MODES.index('online')]-data[:, MODES.index(key)]
            for label, delta in zip(['paired', *SKIES], [diff.mean(0), *diff]):
                low, high = np.quantile(delta[idx].mean(1), [.025, .975])
                contrasts.append(dict(metric=metric, reference=key, sky=label,
                                      mean=delta.mean(), low=low, high=high,
                                      negative=int((delta<0).sum())))
                print(metric, key, label, delta.mean(), low, high)
    write(ROOT/'contrasts.csv', contrasts)
    delta = (error[:, 2]-error[:, 0]).mean(0)
    i = delta.argmax()
    print('Worst release', STARTS[i], delta[i], error[:, 2, i]-error[:, 0, i],
          'lost exposures', np.sum(counts!=1008))


if __name__=='__main__':
    report()

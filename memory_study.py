"""Matched releases with two source orientations and three history controls."""
from pathlib import Path
import numpy as np
import dynamics as D
from adaptive import CUT, fly, update, measurements
from adaptive_study import audit, observing, write
from evaluate_flock import score
from fourier_memory import Memory, coverage
from local_flock import BUDGET

STARTS = range(80000, 80064)
SKIES = (.573, .707)
MODES = ('raw', 'frozen', 'online', 'rotated')
ROOT = Path('evidence/memory')
CACHE = Path('runs/memory')


def sky_frame(h, rotated):
    # Express inertial baselines in the source axes for visibility synthesis only.
    if not rotated:
        return h
    out = h.copy()
    out[..., 0], out[..., 1] = h[..., 1], -h[..., 0]
    out[..., 3], out[..., 4] = h[..., 4], -h[..., 3]
    return out


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    ref, commands, _ = fly('fixed_ensemble', STARTS)
    rows, flights, inputs = [], [], []
    for index, target in enumerate(SKIES):
        vis = measurements(sky_frame(ref[:, :CUT+1], index), STARTS, target, 1.15)
        w, _ = update(ref, commands, STARTS, vis)
        for mode in MODES:
            memory = None if mode=='raw' else Memory(len(STARTS), mode)
            h, u, _ = fly('fixed_ensemble', STARTS, update_at=CUT, weights=w, memory=memory)
            np.testing.assert_array_equal(h[:, :CUT+1], ref[:, :CUT+1])
            np.testing.assert_array_equal(u[:, :CUT], commands[:, :CUT])
            gap = audit(h, u)
            fuel = D.MASS-h[:, -1, :, 6]
            if fuel.max()>BUDGET+1e-11:
                raise ValueError('Fuel budget exceeded')
            b = D.baselines(h)
            mid = (b[:, 1:]+b[:, :-1])/2
            mask = observing(u)
            print(target, mode, 'minimum m', gap.min(), 'pairs', mask.sum((1, 2)).min())
            for i, start in enumerate(STARTS):
                rows.append(dict(target=target, mode=mode, start=start, gap_m=gap[i],
                                 fuel_g=1000*fuel[i].sum(), pairs=mask[i].sum(),
                                 cells=coverage(mid[i][mask[i]])))
            flights.append(h)
            inputs.append(u)
    n = len(MODES)*len(STARTS)
    u = np.concatenate(inputs)
    h = np.concatenate(flights)
    np.savez(CACHE/'trajectories.npz', h=h, u=u)
    h[n:] = sky_frame(h[n:], True)
    results = []
    for j, target in enumerate(SKIES):
        part = slice(j*n, (j+1)*n)
        results.append(score(h[part], u[part], starts=STARTS, target=target, source_width=1.15))
    radius, width, flag = (np.concatenate(a) for a in zip(*results))
    np.savez_compressed(ROOT/'fits.npz', radius=radius, width=width, flag=flag)
    for i, row in enumerate(rows):
        row.update(mae_mas=1000*abs(radius[i]-row['target']).mean(), flags=int(flag[i].sum()))
    write(ROOT/'trials.csv', rows)


if __name__=='__main__':
    run()

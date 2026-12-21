"""Exploratory first-burn intervention, holding seven other flight paths fixed."""
import numpy as np
from fisher_study import STARTS, MODES, STRESS, SKIES, ROOT, CACHE, CUT, D, write
from fisher_flight import survey, forecast, precision, jacobian, information, route, L


def alternatives(batch, nominal, noise, loss):
    h, _, w, f, eps, links, *_ = batch
    y = h[:, -1]
    obs = y.copy()
    obs[..., :6] += eps[:, CUT]*noise
    rel, ok = D.edges(obs)
    ok &= links[:, CUT]>=loss
    options = L.actions(np.where(ok[..., None], rel, 0.), ok)[..., 1:11, :]
    model = w.argmax(-1)
    predicted = forecast(rel, ok, y[...,6], options, model, f)[3]
    # Each deputy propagates independently. Splice one candidate at a time
    # into the reference trajectory to recover its three local exposure packets.
    alt = D.propagate(np.repeat(y[:, :, None, :], 10, axis=2), options)
    result = np.broadcast_to(f[:, :, None], (*options.shape[:-1], 3, 3)).copy()
    size = len(h)
    frozen = np.zeros((size*10, D.N, 3))
    for k in range(CUT+1, CUT+4):
        nxt = D.propagate(alt, np.zeros_like(options))
        def splice(t, state, i):
            positions = nominal[:, t, :, :3]+noise*eps[:, t, :, :3]
            p = np.repeat(positions[:, None], 10, axis=1)
            p[:, :, i] = state[:, i, :, :3]+noise*eps[:, t, i, None, :3]
            return p.reshape(-1, D.N, 3)
        for i in range(D.N):
            b, valid = route(splice(k, alt, i), splice(k+1, nxt, i), frozen)
            b = b[:, i].reshape(size, 10, D.K, 3)
            ok = valid[:, i].reshape(size, 10, D.K)&(links[:, k, i, None]>=loss)
            result[:, i] += information(jacobian(b, model[:, i]), ok)
        alt = nxt
    return predicted, 1000/np.sqrt(precision(result))


def run():
    rows = []
    for target in SKIES:
        with np.load(CACHE/f'{target}.npz') as f:
            states = f['h'].reshape(2,4,6,len(STARTS),D.STEPS+1,D.N,7)
            commands = f['u'].reshape(2,4,6,len(STARTS),D.STEPS,D.N,3)
        for j in range(2):
            batch = survey(STARTS, target, bool(j))
            for c, (case, params) in enumerate(STRESS.items()):
                idx = MODES.index('fisher')
                path = states[j,c,idx]
                u = commands[j,c,idx]
                np.testing.assert_allclose(u[:, CUT+1:CUT+4], 0.)
                predicted, actual = alternatives(batch, path, *params)
                best = predicted.argmin(-1)
                options = L.actions(*D.edges(path[:, CUT]))[..., 1:11, :]
                chosen = np.linalg.norm(options-u[:, CUT, :, None], axis=-1).argmin(-1)
                def select(ids):
                    return np.take_along_axis(actual, ids[..., None], -1)[..., 0]
                expected = np.load(CACHE/'forecasts.npy', mmap_mode='r').reshape(
                    2,2,4,6,len(STARTS),12,D.N,3)[SKIES.index(target), j, c, idx, :, 0, :, 2]
                np.testing.assert_allclose(select(chosen), expected, atol=1e-8)
                for i, seed in enumerate(STARTS):
                    rows.append(dict(target=target, angle=90*j, case=case, seed=seed,
                        best_fraction=(select(best)[i]<=actual[i].min(-1)+1e-9).mean(),
                        oracle_gain=(actual[i].mean(-1)-actual[i].min(-1)).mean(),
                        forecast_gain=(actual[i].mean(-1)-select(best)[i]).mean(),
                        flown_gain=(actual[i].mean(-1)-select(chosen)[i]).mean()))
    write(ROOT/'alternatives.csv', rows)
    for case in STRESS:
        cells = [r for r in rows if r['case']==case]
        print(case, {k:np.mean([r[k] for r in cells]).item() for k in list(rows[0])[4:]})


if __name__=='__main__':
    run()

"""Frozen policies. Pool visibilities only in the postflight evaluator."""
import torch
import numpy as np
from adaptive_study import D, CUT, GRID, observing, write, predict, coords, profile, audit
from adaptive_repeat import EXTENDED, draw
from flock_learning import Actor, prepare, rollout, SEEDS, EVIDENCE, OUT
from local_flock import SCIENCE, BUDGET

STARTS = range(77000, 77048)
TARGET = .731


def policies():
    for mode in ('static', 'raw', 'tempered'):
        yield mode, 0, mode, None
    with np.load(EVIDENCE/'actors.npz') as f:
        for name in ('bc', 'warm', 'scratch'):
            for seed in SEEDS:
                actor = Actor()
                actor.load_state_dict({k:torch.from_numpy(f[f'{name}{seed}.{k}'])
                                       for k in actor.state_dict()})
                yield name, seed, 'tempered', actor.eval()


def score(h, u, *, starts=STARTS, target=TARGET, source_width=1.35, voltage=None):
    use = SCIENCE[CUT:]
    mask = observing(u)[:, CUT:][:, use]
    b = D.baselines(h[:, CUT:])
    q = coords(((b[:, 1:]+b[:, :-1])/2)[:, use])
    v = predict(target, coords(b), source_width)
    sky = .15*((v[:, 1:]+v[:, :-1])[:, use]+4*predict(target, q, source_width))/6
    if voltage is not None:
        sky *= voltage[:, use]
    data = []
    for i in range(len(h)):
        phase, noise = draw(i % len(starts), starts.start)
        data.append((phase[:8, use]*sky[i]+noise[:8, use])*mask[i])
    data = np.stack(data)
    scores = np.empty((len(h), 8, len(EXTENDED), len(GRID)))
    for j, width in enumerate(EXTENDED):
        for k, r in enumerate(GRID):
            template = predict(r, q, width)*mask
            dot = np.einsum('bitp,btp->bi', data, template.conj()).real
            power = (abs(template)**2).sum((1, 2))
            if (power<=0).any():
                raise ValueError('No signal')
            scores[:, :, j, k] = np.maximum(dot, 0)**2/power[:, None]
        print('Width', width)
    return profile(scores, EXTENDED)


@torch.no_grad()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    batch = prepare(STARTS, mixed=False)
    states, commands, rows = [], [], []
    for name, seed, mode, actor in policies():
        h, u, changes, _, _ = rollout(batch, mode, actor)
        states.append(h)
        commands.append(u)
        gap = audit(h, u)
        fuel = (D.MASS-h[:, -1, :, 6])*1000
        assert fuel.max()<=1000*BUDGET+1e-8
        print(name, seed, 'min m', gap.min(), 'interventions', changes.sum())
        for i, start in enumerate(STARTS):
            rows.append(dict(policy=name, seed=seed, start=start, gap_m=gap[i],
                             fuel_g=fuel[i].sum(), overrides=changes[i],
                             exposures=observing(u)[i, CUT:].sum()))
    h, u = np.concatenate(states), np.concatenate(commands)
    np.savez(OUT/'flights.npz', h=h, u=u)
    write(OUT/'audit.csv', rows)
    radii, widths, flags = score(h, u)
    np.savez_compressed(EVIDENCE/'fits.npz', radius=radii, width=widths, flag=flags)
    for i, row in enumerate(rows):
        row.update(mae_mas=1000*abs(radii[i]-TARGET).mean(), flags=flags[i].sum())
    write(EVIDENCE/'pilot.csv', rows)


if __name__ == '__main__':
    run()

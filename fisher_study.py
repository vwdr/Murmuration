"""Crossed radius, orientation, link loss and navigation pilot."""
import numpy as np
import torch
from fisher_flight import ROOT, CACHE, Student, survey, flight
from memory_study import SKIES, sky_frame, observing, write, audit, D, CUT, BUDGET
from evaluate_flock import score

STARTS = range(84000, 84024)
MODES = ('raw','memory','fixed','fisher','bc','warm')
STRESS = {'nominal':(1.,0.), 'loss':(1.,.25), 'nav':(10.,0.), 'both':(10.,.25)}


def load(label):
    actor = Student()
    with np.load(ROOT/'actors.npz') as params:
        actor.load_state_dict({k:torch.from_numpy(params[label+'.'+k]) for k in actor.state_dict()})
    return actor.eval()


@torch.no_grad()
def simulate():
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    actors = {label:load(label) for label in ('bc','warm')}
    rows, forecasts = [], []
    for target in SKIES:
        states, commands = [], []
        for angle in (0, 90):
            batch = survey(STARTS, target, angle==90)
            for case, (noise, loss) in STRESS.items():
                for mode in MODES:
                    h,u,over,trace,_,_ = flight(batch, mode, noise, loss, actors.get(mode))
                    np.testing.assert_array_equal(h[:, :CUT+1], batch[0])
                    np.testing.assert_array_equal(u[:, :CUT], batch[1])
                    states.append(h)
                    commands.append(u)
                    forecasts.append(trace)
                    fuel = D.MASS-h[:, -1, :, 6]
                    if fuel.max()>BUDGET+1e-11:
                        raise ValueError('Fuel budget')
                    count = observing(u)[:, CUT:].sum((1,2))
                    gap = audit(h,u)
                    for i, seed in enumerate(STARTS):
                        a, b, c = trace[i].transpose(2,0,1)
                        rows.append(dict(target=target, angle=angle, case=case, mode=mode, seed=seed,
                                         gap_m=gap[i], fuel_g=1000*fuel[i].sum(), pairs=count[i],
                                         overrides=over[i], start_sd=a[0].mean(), end_sd=c[-1].mean(),
                                         forecast_mae=abs(b-c).mean(), predicted_drop=(a-b).mean(),
                                         actual_drop=(a-c).mean()))
                print(target, angle, case, len(rows))
        np.savez(CACHE/f'{target}.npz', h=np.concatenate(states), u=np.concatenate(commands))
    write(CACHE/'audit.csv', rows)
    np.save(CACHE/'forecasts.npy', np.concatenate(forecasts))
    return rows


def evaluate(rows):
    results = []
    for target in SKIES:
        with np.load(CACHE/f'{target}.npz') as f:
            h, u = f['h'], f['u']
        h[len(h)//2:] = sky_frame(h[len(h)//2:], True)
        results.append(score(h, u, starts=STARTS, target=target, source_width=1.15))
    radius, width, flag = (np.concatenate(a) for a in zip(*results))
    np.savez_compressed(ROOT/'fits.npz', radius=radius, width=width, flag=flag)
    for i, row in enumerate(rows):
        row.update(mae_mas=1000*abs(radius[i]-float(row['target'])).mean(), flags=int(flag[i].sum()))
    write(ROOT/'trials.csv', rows)


if __name__=='__main__':
    evaluate(simulate())

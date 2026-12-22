"""Enforce a pure information floor after serial bargaining, with explicit withdrawal."""
import numpy as np
import dynamics as D
import instrument as I
from network import scenarios
from inverse_flights import LAYOUTS, track
from missing_burns import BURN
from imaging_audit import CUT, observing, SPLIT, write, exposures
from imaging_solver import operator
from reliability import sky, TARGETS
from reliability_maps import smooth
from missing_entropy import estimate, RESTORE
from utility_releases import HELD, ROOT
from utility_replay import case
from utility_report import records
from utility_eval import propagate, signal
from utility_game import IDS, FULL, MIN_GAIN_NAT, settle, payoffs, replies
from aperture_audit import paired

REPLAY_TOL_UJY2 = 1e-6


def withdraw(edges,cost,science,profile):
    """Only withdraw. Each failed check removes at least one remaining burn."""
    command = profile.copy()
    for _ in range(D.N+1):
        raw = replies(science,np.zeros_like(cost),command)
        gain = raw[IDS,command]-raw[:,0]
        net = replies(edges,cost,command)
        remove = (command!=0)&((gain<MIN_GAIN_NAT)|(net[IDS,command]<=net[:,0]))
        if not remove.any():
            return command,gain
        command[remove] = 0
    raise ArithmeticError('Withdrawal failed to terminate')


def run():
    scores = {(int(r['seed']),r['layout'],r['target'],r['policy']):r for r in records('scores')}
    rows = []
    for seed in HELD:
        for layout in LAYOUTS:
            for target in TARGETS:
                (tables,dv),phot,voltage,noise = case(seed,layout,target)
                edges,cost = payoffs(tables,dv,FULL)
                serial = settle(edges,cost,True)[0]
                command,gain = withdraw(edges,cost,tables[0],serial)
                paths,burns,beams,gaps,overrides = propagate(*track(seed,layout),np.stack([serial,command]),
                                                            scenarios([seed])[1],seed)
                truth = sky(target)
                errors = []
                for p,b,g in zip(paths,burns,beams,strict=True):
                    mask = observing(b[None])[0,SPLIT:]
                    samples,amp,_,_ = exposures(p,b,g,seed)
                    vis = signal(samples,amp,truth)*voltage[mask]+noise[mask]
                    flux = estimate(operator(samples[1]/I.WAVE),vis,phot)
                    errors.append(1e12*np.mean((RESTORE@flux-smooth(truth).ravel())**2))
                key = seed,layout,target
                np.testing.assert_allclose(errors[0],float(scores[key+('serial',)]['mse_ujy2']),
                                           atol=REPLAY_TOL_UJY2,rtol=0)
                burn_count = np.count_nonzero(command)
                assert np.all(gain[command!=0]>=MIN_GAIN_NAT)
                fuel = 1000*(paths[1,BURN-CUT,:,6]-paths[1,-1,:,6]).sum()
                rows.append(dict(seed=seed,layout=layout,target=target,burns=burn_count,
                                 withdrawn=np.count_nonzero(serial)-burn_count,fuel_g=fuel,
                                 overrides=overrides[1],gap_m=gaps[1],mse_ujy2=errors[1],
                                 coast_gain=float(scores[key+('coast',)]['mse_ujy2'])-errors[1],
                                 serial_gain=errors[0]-errors[1]))
    write(ROOT/'floor.csv',rows)
    contrasts = []
    for k in ('burns','withdrawn','fuel_g','coast_gain','serial_gain'):
        means = np.array([np.mean([r[k] for r in rows if r['seed']==s]) for s in HELD])
        contrasts.append(paired(k,means))
        print(contrasts[-1])
    write(ROOT/'floor_intervals.csv',contrasts)


if __name__=='__main__':
    run()

"""Offline unilateral burn comparisons. No command is sent back to the policy."""
import numpy as np
from scipy.stats import spearmanr
import dynamics as D
import instrument as I
import local_flock as L
from network import scenarios
from rigid_flight import advance
from pointing import pair_gains
from imaging_audit import CUT, SPLIT, exposures, observing, write
from imaging_solver import operator
from inverse_flights import track, LAYOUTS
from inverse_bench import PHOT_SIGMA_JY, entropy, fourier, predict, MOTION_WEIGHTS
from reliability import STARTS, TARGETS, sky, FLUX_JY, station_errors
from reliability_maps import smooth
from missing_entropy import ROOT, RESTORE, METRIC, estimate, information, posterior
from aperture_audit import paired

BURN = 64
DRAWS = 4
ACTIONS = ('coast','+x','-x','+y','-y','recorded')
DIRECTIONS = np.array([[0.,0,0],[1.,0,0],[-1.,0,0],[0.,1,0],[0.,-1,0]])
MASS_TOL_KG = 1e-9
REPLAY_TOL = 1e-8


def branches(seed,layout):
    path,commands,gains = track(seed,layout)
    vehicle = int(seed%D.N)
    n = len(ACTIONS)
    paths,cmd,beam = (np.repeat(a[None],n,axis=0) for a in (path,commands,gains))
    cmd[:-1,BURN,vehicle] = L.THROTTLE*DIRECTIONS
    torque = scenarios([seed])[1]
    clearance = np.full(n,np.inf)
    for k in range(BURN,D.STEPS):
        j = k-CUT
        paths[:,j+1],gap,voltage,_ = advance(paths[:,j],cmd[:,k],torque[:,k])
        beam[:,j] = pair_gains(voltage)
        clearance = np.minimum(clearance,gap)
    np.testing.assert_allclose(paths[-1],path,rtol=0,atol=REPLAY_TOL)
    np.testing.assert_allclose(beam[-1],gains,rtol=0,atol=REPLAY_TOL)
    if clearance.min()<D.KEEP or D.MASS-paths[...,6].min()>L.BUDGET+MASS_TOL_KG:
        raise ArithmeticError(f'Infeasible branch at {seed}')
    masks = observing(cmd)[:,SPLIT:]
    assert np.all(masks==masks[0])
    for i,name in enumerate(ACTIONS[:-1]):
        samples,gain,_,_ = exposures(paths[i],cmd[i],beam[i],seed)
        fuel_g = 1000*(paths[i,BURN-CUT,vehicle,6]-paths[i,BURN-CUT+1,vehicle,6])
        yield name,samples,gain,masks[i],clearance[i],fuel_g


def risk(gram,initial):
    """Expected smoothed pixel variance in (μJy/pixel)² at frozen entropy curvature."""
    return 1e12*np.sum(METRIC*posterior(gram,initial))/len(RESTORE)


def evaluate(layout):
    rows,comparisons = [],[]
    for seed in STARTS:
        for name,samples,gain,mask,gap,fuel in branches(seed,layout):
            past = mask[:BURN-SPLIT].sum()
            uv = samples[1]/I.WAVE
            matrix = operator(uv)
            gram = information(matrix)+PHOT_SIGMA_JY**-2
            basis = [fourier(b/I.WAVE) for b in samples]
            if name=='coast':
                rng = np.random.default_rng([seed,917])
                phot = rng.normal(FLUX_JY,PHOT_SIGMA_JY,DRAWS)
                voltage = np.stack([station_errors(rng.normal(size=(len(mask),D.N,2)),True)[mask]
                                    for _ in range(DRAWS)])
                noise = I.SIGMA*(rng.normal(size=voltage.shape)+1j*rng.normal(size=voltage.shape))
                prior,history = {},{}
                history_gram = information(matrix[:past])+PHOT_SIGMA_JY**-2
            for target in TARGETS:
                reference = sky(target)
                truth = smooth(reference).ravel()
                signal = gain*sum(w*predict(b,reference) for b,w in zip(basis,MOTION_WEIGHTS,strict=True))
                vis = voltage*signal+noise
                if name=='coast':
                    history[target] = vis[:,:past].copy()
                    prior[target] = [estimate(matrix[:past],v[:past],f) for v,f in zip(vis,phot,strict=True)]
                np.testing.assert_array_equal(vis[:,:past],history[target])
                rhs = (vis@matrix.conj()).real/I.SIGMA**2+phot[:,None]/PHOT_SIGMA_JY**2
                for draw,initial in enumerate(prior[target]):
                    predicted = risk(gram,initial)
                    before = risk(history_gram,initial)
                    flux = entropy(gram,rhs[draw],phot[draw]/len(gram))
                    error = 1e12*np.mean((RESTORE@flux-truth)**2)
                    rows.append(dict(seed=seed,vehicle=seed%D.N,target=target,draw=draw,action=name,
                                     gap_m=gap,fuel_g=fuel,prior_ujy2=before,predicted_ujy2=predicted,
                                     actual_ujy2=error))
        for target in TARGETS:
            for draw in range(DRAWS):
                case = [r for r in rows if r['seed']==seed and r['target']==target and r['draw']==draw]
                forecast,actual = np.array([[r['predicted_ujy2'],r['actual_ujy2']] for r in case]).T
                choice = forecast.argmin()
                comparisons.append(dict(seed=seed,target=target,draw=draw,choice=ACTIONS[choice],
                                        rho=spearmanr(forecast,actual).statistic,
                                        predicted_gain=forecast[0]-forecast[choice],
                                        coast_gain=actual[0]-actual[choice],random_gain=actual.mean()-actual[choice],
                                        oracle_gain=actual[0]-actual.min(),coast_ujy2=actual[0]))
        print(seed,len(rows))
    write(ROOT/f'{layout}_branches.csv',rows)
    write(ROOT/f'{layout}_choices.csv',comparisons)
    intervals = []
    for k in ('rho','predicted_gain','coast_gain','random_gain','oracle_gain','coast_ujy2'):
        delta = np.array([np.mean([r[k] for r in comparisons if r['seed']==s]) for s in STARTS])
        intervals.append(paired(k,delta))
        print(intervals[-1])
    write(ROOT/f'{layout}_intervals.csv',intervals)


if __name__=='__main__':
    for layout in LAYOUTS:
        evaluate(layout)

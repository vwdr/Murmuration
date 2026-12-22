"""Score simultaneous proposals using independent rigid-body and image replays."""
import numpy as np
import dynamics as D
import instrument as I
import local_flock as L
from burn_planning import independent_guard, RANGE_NOISE_M, RATE_NOISE_M_S
from network import scenarios
from rigid_flight import advance
from pointing import pair_gains
from imaging_audit import CUT, SPLIT, observing, exposures, write
from imaging_solver import operator
from inverse_bench import fourier, predict, MOTION_WEIGHTS, PHOT_SIGMA_JY
from inverse_flights import track, LAYOUTS
from reliability import TARGETS, sky, station_errors, FLUX_JY
from reliability_maps import smooth
from missing_entropy import estimate, RESTORE
from missing_burns import BURN, MASS_TOL_KG
from utility_local import packets, tables, ACTIONS, COUNT
from utility_game import (POLICIES, FULL, COAST, IDS, payoffs, replies, settle, diagnostics)
from utility_releases import ROOT, HELD


def profiles(scores,dv,seed):
    proposals = {'coast':COAST}
    audit = {}
    for label,prices in POLICIES.items():
        edges,cost = payoffs(scores,dv,prices)
        command,steps,status = settle(edges,cost)
        proposals[label] = command
        audit[label] = dict(steps=steps,status=status,**diagnostics(edges,cost,command))
    edges,cost = payoffs(scores,dv,FULL)
    command,steps,status = settle(edges,cost,True)
    proposals['serial'] = command
    audit['serial'] = dict(steps=steps,status=status,**diagnostics(edges,cost,command))
    joint = proposals['full']
    proposals['random'] = np.where(joint,np.random.default_rng([seed,177]).integers(1,COUNT,D.N),0)
    for i in IDS:
        proposals[f'without{i}'] = np.where(IDS==i,0,joint)
    return proposals,audit


def propagate(path,cmd,gains,profiles,torque,seed):
    """Hold later science controls at zero and propagate every distinct action profile."""
    n = len(profiles)
    paths,burns,beams = (np.repeat(a[None],n,axis=0) for a in (path,cmd,gains))
    burns[:,BURN:] = 0.
    burns[:,BURN] = ACTIONS[profiles]
    ranging = np.random.default_rng([seed,1127])
    overrides = np.zeros(n,int)
    gap = np.full(n,np.inf)
    for k in range(BURN,D.STEPS):
        j = k-CUT
        uncertainty = ranging.normal(size=(1,D.N,D.N,6))*np.array([RANGE_NOISE_M]*3+[RATE_NOISE_M_S]*3)
        safe = independent_guard(paths[:,j],burns[:,k],uncertainty)
        left = np.maximum(0.,L.BUDGET-(D.MASS-paths[:,j,:,6:7]))
        safe *= np.minimum(1.,left*D.VE/(D.THRUST*D.DT*D.norm(safe)+1e-25))
        overrides += (np.linalg.norm(safe-burns[:,k],axis=-1)>1e-10).sum(1)
        burns[:,k] = safe
        paths[:,j+1],clearance,voltage,_ = advance(paths[:,j],burns[:,k],torque[:,k])
        gap = np.minimum(gap,clearance)
        beams[:,j] = pair_gains(voltage)
    if np.min(gap)<D.KEEP or D.MASS-paths[...,6].min()>L.BUDGET+MASS_TOL_KG:
        raise ArithmeticError(f'Infeasible counterfactual, minimum gap {gap.min()} m')
    return paths,burns,beams,gap,overrides


def signal(samples,gain,truth):
    return gain*sum(w*predict(fourier(b/I.WAVE),truth)
                    for w,b in zip(MOTION_WEIGHTS,samples,strict=True))


def evaluate(seed,layout,rows,agents,games):
    path,cmd,gains = track(seed,layout)
    packet = packets(seed,layout)
    past = len(packet[0])
    mask = observing(cmd[None])[0,SPLIT:]
    assert past==mask[:BURN-SPLIT].sum()
    rng = np.random.default_rng([seed,1071])
    voltage = station_errors(rng.normal(size=(len(mask),D.N,2)),True)
    noise = I.SIGMA*(rng.normal(size=mask.shape)+1j*rng.normal(size=mask.shape))
    torque = scenarios([seed])[1]
    samples,gain,_,_ = exposures(path,cmd,gains,seed)
    for target in TARGETS:
        key = dict(seed=seed,layout=layout,target=target)
        truth = sky(target)
        reference = smooth(truth).ravel()
        phot = rng.normal(FLUX_JY,PHOT_SIGMA_JY)
        history = signal(samples[:,:past],gain[:past],truth)*voltage[mask][:past]+noise[mask][:past]
        scores,dv = tables(packet,history,phot)
        proposed,audit = profiles(scores,dv,seed)
        unique,index = np.unique(np.stack(list(proposed.values())),axis=0,return_inverse=True)
        paths,burns,beams,gaps,overrides = propagate(path,cmd,gains,unique,torque,seed)
        errors,fuel = [],[]
        for p,b,g in zip(paths,burns,beams,strict=True):
            active = observing(b[None])[0,SPLIT:]
            assert np.array_equal(active[:BURN-SPLIT],mask[:BURN-SPLIT])
            positions,amp,_,_ = exposures(p,b,g,seed)
            vis = signal(positions,amp,truth)*voltage[active]+noise[active]
            np.testing.assert_allclose(vis[:past],history,rtol=0,atol=1e-12)
            fit = estimate(operator(positions[1]/I.WAVE),vis,phot)
            errors.append(1e12*np.mean((RESTORE@fit-reference)**2))
            fuel.append(1000*(p[BURN-CUT,:,6]-p[-1,:,6]).sum())
        lookup = dict(zip(proposed,index.ravel(),strict=True))
        for label in ('coast','random','science','fuel','full','serial'):
            j = lookup[label]
            rows.append(dict(**key,policy=label,burns=np.count_nonzero(proposed[label]),fuel_g=fuel[j],
                             overrides=overrides[j],gap_m=gaps[j],mse_ujy2=errors[j],gain_ujy2=errors[lookup['coast']]-errors[j]))
        for label,stats in audit.items():
            games.append(dict(**key,policy=label,**stats))
        joint = proposed['full']
        utility = replies(*payoffs(scores,dv,FULL),joint)
        for i in IDS:
            agents.append(dict(**key,vehicle=i,action=joint[i],samples=packet[1][i].sum(),
                               utility_nat=utility[i,joint[i]]-utility[i,0],
                               gain_ujy2=errors[lookup[f'without{i}']]-errors[lookup['full']]))


if __name__=='__main__':
    rows,agents,games = [],[],[]
    for seed in HELD:
        for layout in LAYOUTS:
            evaluate(seed,layout,rows,agents,games)
        print(seed,len(rows))
    for name,records in [('scores',rows),('agents',agents),('games',games)]:
        write(ROOT/f'{name}.csv',records)

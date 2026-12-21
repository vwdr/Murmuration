"""Paired post-survey planning in a coupled body and orbital simulation."""
from pathlib import Path
import numpy as np
import dynamics as D
import local_flock as L
from adaptive import CUT
from adaptive_study import write, observing
from burn_planning import (global_plan, local_plan, independent_guard,
                           RANGE_NOISE_M, RATE_NOISE_M_S)
from evaluate_flock import score
from fisher import PRIOR, information, jacobian, precision
from memory_study import sky_frame
from network import neighbors
from network_flight import prepare
from pointing import pair_gains
from rigid_flight import initialize, advance

ROOT = Path('evidence/planning')
CACHE = Path('runs/planning')
STARTS = range(91000, 91012)
RADII_ARCSEC = (.573, .707)
WIDTH_SCALE = 1.15
POLICIES = ('one','two','central')
OUTAGE_END = CUT+24
FUEL_TOL_KG = 1e-10
THROTTLE_TOL = 1e-10


def fleet_prior(survey, commands, nav, model):
    """All unique quiet survey pairs contribute once to the central prior."""
    positions = survey[...,:3]+nav[:,:CUT+1,:,:3]
    mid = (positions[:,1:]+positions[:,:-1])/2
    slopes = jacobian(D.baselines(mid),model)
    return PRIOR+information(slopes,observing(commands)).sum(1)


def simulate(batch, seeds, policy, burst, *, local=None, joint=None):
    """Fly 72 minutes after the survey. Optional planners receive navigation and their own observing program."""
    survey, burns, weights, prior, nav, links, disturbance = batch
    count = len(seeds)
    rows = np.arange(count)
    isolation_id = np.asarray(seeds)%D.N
    model = weights.argmax(-1)
    fleet_model = weights.mean(1).argmax(-1)
    fleet_info = fleet_prior(survey,burns,nav,fleet_model)
    local_info = prior.copy()
    state = initialize(survey[:,-1])
    history, commands, gains, angles = [state], [], [], []
    min_gap_m = np.full(count,np.inf)
    improvements = np.zeros(count)
    coast_count, override_count = np.zeros((2,count),int)
    recovered_sec = np.full(count,-1.)
    sensor_rng = [np.random.default_rng([seed,912]) for seed in seeds]
    for k in range(CUT,D.STEPS):
        estimate = state[...,:7].copy()
        estimate[...,:6] += nav[:,k]
        channel = links[:,k] if burst else np.ones_like(links[:,k])
        ids,_,heard,relative = neighbors(estimate,channel)
        if burst and k>=OUTAGE_END:
            restored = heard[rows,isolation_id].any(-1)&(recovered_sec<0)
            recovered_sec[restored] = (k-OUTAGE_END)*D.DT
        throttle = np.zeros_like(state[...,:3])
        if k%L.STRIDE==0:
            mass_kg = state[...,6]
            options = L.actions(relative,heard)[...,1:11,:].copy()
            blind = ~heard.any(-1)
            options[blind] = 0.
            coast_count += blind.sum(-1)
            remaining_sec = (D.STEPS-k)*D.DT
            flock = L.utility(relative,heard,options,mass_kg,'flock',remaining_sec)
            horizon = policy=='two' and k+L.STRIDE<D.STEPS
            if joint is not None:
                choice = joint(k,estimate,options,flock)
            elif local is not None:
                choice = local(k,relative,heard,mass_kg,options,flock)
            else:
                choice = local_plan(relative,heard,mass_kg,options,model,local_info,flock,horizon)
            if policy=='central':
                choice,improvement = global_plan(estimate,options,fleet_model,fleet_info,flock,choice)
                improvements += improvement
            throttle = np.take_along_axis(options,choice[...,None,None],-2)[...,0,:]
        noise = np.stack([rng.normal(size=(D.N,D.N,6)) for rng in sensor_rng])
        noise *= np.array([RANGE_NOISE_M]*3+[RATE_NOISE_M_S]*3)
        safe = independent_guard(state,throttle,noise)
        override_count += (np.linalg.norm(safe-throttle,axis=-1)>THROTTLE_TOL).sum(-1)
        left = np.maximum(0,L.BUDGET-(D.MASS-state[...,6:7]))
        safe *= np.minimum(1.,left*D.VE/(D.THRUST*D.DT*D.norm(safe)+1e-25))
        state,gap_m,voltage,rms_rad = advance(state,safe,disturbance[:,k])
        min_gap_m = np.minimum(min_gap_m,gap_m)
        gains.append(pair_gains(voltage))
        angles.append(rms_rad)
        if L.SCIENCE[k]:
            mid = (estimate[...,:3]+state[...,:3]+nav[:,k+1,:,:3])/2
            quiet = np.linalg.norm(safe,axis=-1)<THROTTLE_TOL
            seen = heard & quiet[...,None] & quiet[rows[:,None,None],ids]
            pair = mid[...,None,:]-mid[rows[:,None,None],ids]
            amp = (voltage[...,None,:]*voltage[rows[:,None,None],ids]).mean(-1)
            local_info += information(jacobian(pair,model),seen*amp**2)
            # Fleet information for local policies is retained strictly for evaluation.
            available = quiet[:,D.I]&quiet[:,D.J]
            fleet_info += information(jacobian(D.baselines(mid),fleet_model),available*gains[-1]**2)
        history.append(state)
        commands.append(safe)
    fuel_kg = D.MASS-state[...,6]
    if fuel_kg.max()>L.BUDGET+FUEL_TOL_KG:
        raise ArithmeticError('Exceeded individual fuel cap')
    metrics = dict(gap_m=min_gap_m,fuel_g=1000*fuel_kg.sum(-1),coasts=coast_count,
                   guards=override_count,recovery_sec=recovered_sec,objective_gain=improvements,
                   local_sd_mas=(1000/np.sqrt(precision(local_info))).mean(-1),
                   fleet_sd_mas=1000/np.sqrt(precision(fleet_info)))
    return (np.stack(history,1), np.concatenate([burns,np.stack(commands,1)],1),
            np.stack(gains,1),np.stack(angles,1),metrics)


def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    rows, fits = [], []
    for radius in RADII_ARCSEC:
        flights = []
        for angle in (0,90):
            batch = prepare(STARTS,radius,bool(angle),WIDTH_SCALE)
            for burst in (False,True):
                for policy in POLICIES:
                    states,commands,gains,angles,metrics = simulate(batch,STARTS,policy,burst)
                    orbit = np.concatenate([batch[0][:,:CUT],states[...,:7]],axis=1)
                    flights.append((orbit,commands,gains,states[...,7:],angles))
                    pairs = observing(commands)[:,CUT:].sum((1,2))
                    for i,seed in enumerate(STARTS):
                        rows.append(dict(radius_arcsec=radius,angle_deg=angle,burst=int(burst),
                                         policy=policy,start=seed,pairs=pairs[i],
                                         **{key:series[i] for key,series in metrics.items()}))
                    print(radius,angle,burst,policy,metrics['gap_m'].min(),pairs.min())
        orbit,commands,gains,attitude,angles = (np.concatenate(a) for a in zip(*flights))
        np.savez(CACHE/f'{radius}.npz',orbit=orbit,commands=commands,gains=gains,
                 attitude=attitude,angles=angles)
        orbit[len(orbit)//2:] = sky_frame(orbit[len(orbit)//2:],True)
        fits.append(score(orbit,commands,starts=STARTS,target=radius,
                          source_width=WIDTH_SCALE,voltage=gains))
    radii,widths,flags = (np.concatenate(a) for a in zip(*fits))
    np.savez_compressed(ROOT/'fits.npz',radius=radii,width=widths,flag=flags)
    for i,row in enumerate(rows):
        row.update(mae_mas=1000*abs(radii[i]-row['radius_arcsec']).mean(),flags=flags[i].sum())
    write(ROOT/'trials.csv',rows)


if __name__=='__main__':
    run()

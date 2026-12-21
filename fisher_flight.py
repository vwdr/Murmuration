"""Online local information after a shared survey. No truth access in guidance."""
from pathlib import Path
import numpy as np
import torch
import dynamics as D
import local_flock as L
from fourier_memory import route, Memory
from adaptive import CUT, measurements, packets, infer_local
from memory_study import sky_frame
from fisher import PRIOR, jacobian, information, forecast, precision
from flock_learning import Actor, features

ROOT = Path('evidence/fisher')
CACHE = Path('runs/fisher')


def survey(seeds, target, rotated=False, width=1.15, *, initial_orbit=None):
    h, u, _ = L.fly('fixed_ensemble', seeds, initial_orbit=initial_orbit)
    h, u = h[:, :CUT+1], u[:, :CUT]
    vis = measurements(sky_frame(h, rotated), seeds, target, width)
    b, v, ok = packets(h, u, seeds, vis)
    w = infer_local(b, v, ok)
    j = jacobian(b, w.argmax(-1))
    f = PRIOR + information(j, ok).sum(-3)
    eps = np.stack([np.random.default_rng([s, 800]).normal(size=(D.STEPS+1,D.N,6))
                    for s in seeds])*np.array([.01]*3+[.0001]*3)
    links = np.stack([np.random.default_rng([s, 843]).random((D.STEPS,D.N,D.K))
                      for s in seeds])
    return h, u, w, f, eps, links, b, ok


class Student(Actor):
    def __init__(self):
        super().__init__()
        self.edge[0] = torch.nn.Linear(6, 16)


def flight(batch, mode, noise=1., loss=0., actor=None, demos=None, sample=False):
    h, u, w, start, eps, links, b, valid = batch
    model = w.argmax(-1)
    f = start.copy()
    y = h[:, -1]
    mem = None
    if mode=='memory':
        mem = Memory(len(h), 'online')
        for k in range(CUT):
            mem.add(b[:, :, k], valid[:, :, k])
    states, commands, logps, rewards, diagnostics = [], [], [], [], []
    previous_position_m = None
    pending_forecast = None
    overrides = np.zeros(len(h), int)
    for k in range(CUT, D.STEPS+1):
        obs = y.copy()
        obs[..., :6] += noise*eps[:, k]
        if previous_position_m is not None and L.SCIENCE[k-1]:
            pair, seen = route(previous_position_m, obs[..., :3], commands[-1])
            seen &= links[:, k-1]>=loss
            if mem is not None:
                mem.add(pair, seen)
            f += information(jacobian(pair, model), seen)
        previous_position_m = obs[..., :3]
        if k>CUT and k%L.STRIDE==0:
            prior_precision, predicted_sd_mas, flock_score = pending_forecast
            prior_sd_mas = 1000/np.sqrt(prior_precision)
            rewards.append(np.log(precision(f)/prior_precision)+flock_score)
            diagnostics.append(np.stack([prior_sd_mas, predicted_sd_mas, 1000/np.sqrt(precision(f))], -1))
        if k==D.STEPS:
            break
        rel, ok = D.edges(obs)
        ok &= links[:, k]>=loss
        rel = np.where(ok[..., None], rel, 0.)
        cmd = np.zeros_like(y[..., :3])
        if k%L.STRIDE==0:
            mass = y[..., 6]
            remaining = (D.STEPS-k)*D.DT
            options = L.actions(rel, ok)[..., 1:11, :]
            joint, fixed, individual, forecast_sd = forecast(rel, ok, mass, options, model, f)
            flock = L.utility(rel, ok, options, mass, 'flock', remaining)
            if actor is not None or demos is not None:
                x = features(rel, ok, mass, options, remaining, w)
                extra = (individual-individual.mean(-2, keepdims=True))*8
                x = torch.cat([x, torch.from_numpy(extra.clip(-5,5).astype('float32'))[..., None]], -1)
            if actor is not None:
                logits = actor(x)
                if sample:
                    dist = torch.distributions.Categorical(logits=logits/2.5)
                    chosen = dist.sample()
                    logps.append(dist.log_prob(chosen))
                else:
                    chosen = logits.argmax(-1)
                idx = chosen.numpy()
            elif mode in ('raw', 'memory'):
                idx = L.utility(rel, ok, options, mass, 'ensemble', remaining, w, memory=mem).argmax(-1)
            elif mode in ('fixed', 'fisher'):
                idx = (flock+.14*(fixed if mode=='fixed' else joint)).argmax(-1)
            else:
                raise ValueError(mode)
            cmd = np.take_along_axis(options, idx[..., None, None], -2)[..., 0, :]
            predicted_sd_mas = np.take_along_axis(forecast_sd, idx[..., None], -1)[..., 0]
            flock_score = np.take_along_axis(flock, idx[..., None], -1)[..., 0]
            pending_forecast = precision(f), predicted_sd_mas, flock_score
        safe = L.avoid(rel, ok, cmd)
        overrides += (np.linalg.norm(safe-cmd, axis=-1)>1e-8).sum(-1)
        left = np.maximum(0, L.BUDGET-(D.MASS-y[..., 6:]))
        safe *= np.minimum(1., left*D.VE/(D.THRUST*D.DT*D.norm(safe)+1e-25))
        if demos is not None and k%L.STRIDE==0:
            executed = np.linalg.norm(safe-cmd, axis=-1)<1e-7
            demos.append((x[executed], torch.from_numpy(idx[executed])))
        y = D.propagate(y, safe)
        states.append(y)
        commands.append(safe)
    return (np.concatenate([h, np.stack(states, 1)], 1),
            np.concatenate([u, np.stack(commands, 1)], 1), overrides,
            np.stack(diagnostics, 1), logps, np.stack(rewards))

"""Branch after the survey. Each agent scores ten actions from its own packets."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import local_flock as L
import dynamics as D
from adaptive import CUT, measurements, update

OUT = Path('runs/learning')
EVIDENCE = Path('evidence/learning')
SEEDS = (11, 22, 33)


def temper(w):
    p = w.reshape(*w.shape[:-1], 5, 2).sum(-1)
    confidence = 1 + (p*np.log(p.clip(1e-30))).sum(-1)/np.log(5)
    return .1 + confidence.clip(0, 1)[..., None]*(w-.1)


def prepare(seeds, mixed=True):
    h, u, _ = L.fly('fixed_ensemble', seeds)
    h, u = h[:, :CUT+1], u[:, :CUT]
    vis = measurements(h, seeds, .731, 1.35)
    if mixed:
        vis[::2] = measurements(h[::2], seeds[::2], .547, 1.35)
    w, _ = update(h, u, seeds, vis)
    eps = np.stack([np.random.default_rng([s, 800]).normal(size=(D.STEPS, D.N, 6))
                    for s in seeds])*np.array([.01]*3 + [.0001]*3)
    return h, u, w, eps


def features(rel, ok, mass, options, remaining, weights):
    """Single-horizon differences per edge, centered across possible commands."""
    t = min(1080., remaining)
    dv = options[..., None, :]*(D.THRUST*D.DT/mass[..., None, None, None])
    v = rel[..., None, :, 3:]
    r = rel[..., None, :, :3]+t*v-(t-D.DT/2)*dv
    d = np.linalg.norm(r, axis=-1)
    x = d.clip(1)/D.SEP
    gain = L.ensemble(r[..., None, :, :], weights)[..., 0, :]
    f = np.stack([8*gain*(d<D.RANGE), 80*(.6*(x-1)**2+.14*(x+1/x-2)),
                  30*np.exp(-((v-dv)**2).sum(-1)/.02),
                  10*((v[..., 2]-dv[..., 2])/.1)**2,
                  100*((210-d).clip(0)/100)**2], -1)
    return torch.from_numpy(((f-f.mean(-3, keepdims=True)).clip(-5, 5)
                             *ok[..., None, :, None]).astype('float32'))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))

    def forward(self, x):
        return (self.edge(x)-self.edge(torch.zeros_like(x[..., :1, :]))).sum(-2).squeeze(-1)


def reward(rel, ok, weights):
    """Current local utility from observed packets at the end of a burn block."""
    r, v = rel[..., :3], rel[..., 3:]
    gain = L.ensemble(r[..., None, None, :, :], weights)[..., 0, 0, :]
    d = np.linalg.norm(r, axis=-1)
    x = d.clip(1)/D.SEP
    n = 1+ok.sum(-1)
    align = (1+(ok*np.exp(-(v*v).sum(-1)/.02)).sum(-1))/n
    value = (.14*gain-.025*(v[..., 2]/.1)**2-.6*(x-1)**2-.14*(x+1/x-2)
             -30*((210-d).clip(0)/100)**2)
    return .18*L.bird(n, align)+(value*ok).sum(-1)


def rollout(batch, mode='tempered', actor=None, sample=False, demos=None):
    h, u, w, eps = batch
    weights = dict(static=None, raw=w, tempered=temper(w))[mode]
    y = h[:, -1]
    states, actions, logs, rewards = [], [], [], []
    emergencies = np.zeros(len(y), int)
    for k in range(CUT, D.STEPS):
        obs = y.copy()
        obs[..., :6] += eps[:, k]
        rel, ok = D.edges(obs)
        rel = np.where(ok[..., None], rel, 0.)
        cmd = np.zeros_like(y[..., :3])
        if k % L.STRIDE == 0:
            remaining = (D.STEPS-k)*D.DT
            options = L.actions(rel, ok)[..., 1:11, :]
            if actor is not None or demos is not None:
                x = features(rel, ok, y[..., 6], options, remaining, weights)
            if actor is None:
                cmd, _ = L.decide(rel, ok, y[..., 6], 'fixed_ensemble', remaining, weights)
                idx = ((options-cmd[..., None, :])**2).sum(-1).argmin(-1)
            else:
                logits = actor(x)
                if sample:
                    dist = torch.distributions.Categorical(logits=logits/2.5)
                    chosen = dist.sample()
                    logs.append(dist.log_prob(chosen))
                else:
                    chosen = logits.argmax(-1)
                idx = chosen.numpy()
                cmd = np.take_along_axis(options, idx[..., None, None], -2)[..., 0, :]
        safe = L.avoid(rel, ok, cmd)
        emergencies += (np.linalg.norm(safe-cmd, axis=-1)>1e-8).sum(-1)
        left = np.maximum(0, L.BUDGET-(D.MASS-y[..., 6:]))
        safe *= np.minimum(1., left*D.VE/(D.THRUST*D.DT*D.norm(safe)+1e-25))
        if demos is not None and k % L.STRIDE == 0:
            valid = np.linalg.norm(safe-cmd, axis=-1)<1e-7
            demos.append((x[valid], torch.from_numpy(idx[valid])))
        if sample and k % L.STRIDE == L.STRIDE-1:
            rewards.append(reward(rel, ok, weights))
        y = D.propagate(y, safe)
        actions.append(safe)
        states.append(y)
    return (np.concatenate([h, np.stack(states, 1)], 1),
            np.concatenate([u, np.stack(actions, 1)], 1), emergencies, logs, rewards)


def expert(batch):
    demos = []
    rollout(batch, demos=demos)
    return tuple(torch.cat(parts) for parts in zip(*demos))

"""Shared local actor, supervised imitation, then grouped policy gradients."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
import dynamics as D

torch.set_num_threads(1)


class Actor(nn.Module):
    """Permutation invariant. Scalar edge weights multiply equivariant vectors."""
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(3,32), nn.SiLU(), nn.Linear(32,32),
                                  nn.SiLU(), nn.Linear(32,2))

    def forward(self, obs):
        r, v = obs[...,:3]/D.SEP, obs[...,3:6]/.085
        d = r.norm(dim=-1, keepdim=True).clamp_min(.001)
        unit = r/d
        features = torch.cat((d, v.norm(dim=-1,keepdim=True), (v*unit).sum(-1,True)), -1)
        a,b = self.edge(features).chunk(2,-1)
        mask = obs[...,6:]
        return ((a*unit+b*v)*mask).sum(-2)/mask.sum(-2).clamp_min(1.)


def tensor(y):
    rel, ok = D.edges(y)
    return torch.from_numpy(np.concatenate([rel,ok[...,None]],-1).astype(np.float32))


def demos():
    y = D.initial(range(128))
    observations, actions = [], []
    for _ in range(D.STEPS):
        u = D.teacher(*D.edges(y))
        observations.append(tensor(y))
        actions.append(torch.Tensor(u))
        y = D.propagate(y,u)
    return torch.cat(observations).flatten(0,1), torch.cat(actions).flatten(0,1)


def imitate(actor, data):
    x, a = data
    opt = torch.optim.Adam(actor.parameters(),lr=.004)
    for _ in range(450):
        idx = torch.randint(len(a),(512,))
        u = actor(x[idx])
        loss = (u/u.norm(dim=-1,keepdim=True).clamp_min(1.)-a[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print('BC last batch MSE', loss.item())


def improve(actor, seed, updates, bonus=None):
    """Monte Carlo REINFORCE, four independent replicas of each start."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(actor.parameters(),lr=.001)
    for epoch in range(updates):
        starts = rng.integers(1000, 9000, 12)
        y = D.initial(np.repeat(starts,4))
        novelty = bonus(len(y)) if bonus else None
        xs, samples, rewards = [], [], []
        for _ in range(D.STEPS):
            x = tensor(y)
            with torch.no_grad():
                mu = actor(x)
                raw = mu+.16*torch.randn_like(mu)
            u = D.limit(raw.numpy().astype(float))
            z = D.propagate(y,u)
            xs.append(x)
            samples.append(raw)
            rewards.append(D.reward(y,z,u))
            if novelty is not None:
                rewards[-1] += 2*novelty(y,z)
            y = z
        # Baseline excludes this replica. Score the pre-projection Gaussian.
        returns = np.stack(rewards)
        mean = returns.sum(0).mean()
        for t in reversed(range(D.STEPS-1)):
            returns[t] += .98*returns[t+1]
        g = returns.reshape(D.STEPS,-1,4)
        adv = torch.Tensor((4*g-g.sum(-1,keepdims=True))/3).reshape(D.STEPS,-1)
        mu = actor(torch.stack(xs))
        logp = -.5*((torch.stack(samples)-mu)/.16).square().sum((-1,-2))
        loss = -(logp*adv).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),1.)
        opt.step()
        if epoch%5==0 or epoch==updates-1:
            print('update',epoch,'sampled return',round(mean,3),flush=True)


def save(actor, name):
    np.savez(Path('runs')/(name+'.npz'), **{k:v.detach().numpy() for k,v in actor.state_dict().items()})


def load(name):
    actor = Actor()
    path = Path('runs')/(name+'.npz')
    if not path.exists():
        path = Path('checkpoints')/(name+'.npz')
    with np.load(path,allow_pickle=False) as weights:
        actor.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights})
    return actor.eval()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--updates',type=int,default=30)
    args = p.parse_args()
    Path('runs').mkdir(exist_ok=True)
    data = demos()
    for seed in (11,22,33):
        for warm in (True,False):
            print('seed',seed,'warm',warm,flush=True)
            torch.manual_seed(seed)
            actor = Actor()
            if warm:
                imitate(actor,data)
                save(actor,f'bc{seed}')
            torch.manual_seed(100+seed)
            improve(actor,seed,args.updates)
            save(actor,('warm' if warm else 'cold')+str(seed))

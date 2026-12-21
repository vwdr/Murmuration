"""Matched stochastic rollouts with leave-one-replica-out local returns."""
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from adaptive_study import write
from flock_learning import Actor, prepare, rollout, expert, OUT, EVIDENCE, SEEDS


def imitate(actor, x, y):
    opt = torch.optim.Adam(actor.parameters(), lr=.012)
    for _ in range(400):
        i = torch.randint(len(y), (192,))
        loss = cross_entropy(actor(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()


def reinforce(actor, batch, seed, name, trace):
    torch.manual_seed(seed+100)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(actor.parameters(), lr=.008)
    for step in range(16):
        picks = np.tile(rng.choice(len(batch[0]), 6, replace=False), 3)
        _, _, emergency, logs, scores = rollout(tuple(a[picks] for a in batch),
                                                actor=actor, sample=True)
        returns = np.cumsum(np.stack(scores)[::-1], axis=0)[::-1].reshape(len(logs), 3, 6, -1)
        advantage = 1.5*(returns-returns.mean(axis=1, keepdims=True))
        logp = torch.stack(logs)
        loss = -(logp*torch.tensor(advantage.reshape(logp.shape), dtype=torch.float32)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        opt.step()
        trace.append(dict(seed=seed, policy=name, step=step, reward=np.mean(scores),
                          loss=loss.item(), interventions=emergency.sum()))


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    train = prepare(range(75000, 75128))
    x, y = expert(train)
    vx, vy = expert(prepare(range(76000, 76016)))
    np.savez_compressed(OUT/'demos.npz', x=x.numpy(), y=y.numpy())
    print('Training and validation examples', len(y), len(vy))
    trace, params = [], {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        actor = Actor()
        for name in ('bc', 'warm', 'scratch'):
            if name == 'bc':
                imitate(actor, x, y)
            else:
                if name == 'scratch':
                    torch.manual_seed(seed)
                    actor = Actor()
                reinforce(actor, train, seed, name, trace)
            with torch.no_grad():
                print(seed, name, 'validation agreement', (actor(vx).argmax(-1)==vy).float().mean().item())
            for key, val in actor.state_dict().items():
                params[f'{name}{seed}.{key}'] = val.numpy().copy()
    np.savez_compressed(EVIDENCE/'actors.npz', **params)
    write(EVIDENCE/'training.csv', trace)


if __name__ == '__main__':
    run()

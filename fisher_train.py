"""Imitation of the Fisher expert, then local return-to-go policy gradients."""
import numpy as np
import torch
from train_flock import imitate
from adaptive_study import write
from fisher_flight import Student, flight, survey, ROOT


def data(start, n):
    parts = [survey(range(start+j, start+n, 2), r, width=1.35)
             for j, r in enumerate((.547, .731))]
    batch = tuple(np.concatenate(items) for items in zip(*parts))
    examples = []
    flight(batch, 'fisher', demos=examples)
    return batch, *(torch.cat(part) for part in zip(*examples))


def run():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    ROOT.mkdir(parents=True, exist_ok=True)
    train, x, y = data(82000, 64)
    _, vx, vy = data(83000, 16)
    print('Expert commands', len(y), 'validation', len(vy))
    actor = Student()
    imitate(actor, x, y)
    params, trace = {}, []

    def save(label):
        with torch.no_grad():
            print(label, 'agreement', (actor(vx).argmax(-1)==vy).float().mean().item())
            for key, p in actor.state_dict().items():
                params[label+'.'+key] = p.numpy().copy()

    save('bc')
    rng = np.random.default_rng(11)
    opt = torch.optim.Adam(actor.parameters(), lr=.008)
    for step in range(16):
        picks = np.tile(rng.choice(len(train[0]), 6, replace=False), 3)
        subset = tuple(a[picks] for a in train)
        _, _, changes, _, logps, rewards = flight(subset, 'warm', actor=actor, sample=True)
        ret = np.cumsum(rewards[::-1], axis=0)[::-1].reshape(len(logps), 3, 6, -1)
        adv = 1.5*(ret-ret.mean(1, keepdims=True))
        logp = torch.stack(logps)
        loss = -(logp*torch.tensor(adv.reshape(logp.shape), dtype=torch.float32)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        opt.step()
        trace.append(dict(step=step, reward=rewards.mean(), loss=loss.item(),
                          interventions=changes.sum()))
    save('warm')
    write(ROOT/'training.csv', trace)
    np.savez_compressed(ROOT/'actors.npz', **params)


if __name__=='__main__':
    run()

"""Identity-indexed directed links and one-hop exposure summaries."""
import numpy as np
import dynamics as D
from adaptive import CUT
from fisher import jacobian, information

I = np.arange(D.N)[:, None]


def scenarios(seeds, stress=True):
    shape = (D.STEPS, D.N, D.N)
    links, torque = [], []
    for s in seeds:
        rng = np.random.default_rng([s, 891])
        up = np.ones(shape, bool)
        if stress:
            for k in range(CUT, D.STEPS):
                up[k] = rng.random((D.N,D.N)) < np.where(up[k-1], .92, .24)
            up[CUT+16:CUT+24, s%D.N] = False
        links.append(up)
        torque.append(np.random.default_rng([s,892]).normal(size=(D.STEPS,D.N,3))*8e-7)
    return np.stack(links), np.stack(torque)


class Tracker:
    """Count transitions only across successive opportunities to hear the same ID."""
    def __init__(self, n, pooled=False):
        self.pooled = pooled
        self.last = np.full((n,D.N,D.N), -1, int)
        self.counts = np.zeros((n,D.N,D.N,2,2))

    def update(self, ids, eligible, heard):
        batch = np.arange(len(ids))[:,None,None]
        last = self.last[batch,I,ids]
        b,i,k = np.nonzero(eligible & (last>=0))
        self.counts[b,i,ids[b,i,k],last[b,i,k],heard[b,i,k].astype(int)] += 1
        self.last.fill(-1)
        self.last[batch,I,ids] = np.where(eligible, heard.astype(int), -1)
        counts = (self.counts.sum(2,keepdims=True) if self.pooled
                  else self.counts[batch,I,ids])
        # Independent Beta(1,1) transition priors. No simulator probabilities.
        p = (counts[...,1]+1)/(counts.sum(-1)+2)
        current = heard.astype(float)
        forecasts = []
        for _ in range(3):
            current = current*p[...,1]+(1-current)*p[...,0]
            forecasts.append(current)
        return np.stack(forecasts,-2)


def neighbors(obs, links):
    batch = np.arange(len(obs))[:,None,None]
    delta = obs[:, None, :, :6]-obs[:, :, None, :6]
    dist = np.linalg.norm(delta[..., :3], axis=-1)+np.eye(D.N)*1e10
    ids = dist.argsort(-1)[..., :D.K]
    eligible = dist[batch,I,ids]<D.RANGE
    heard = eligible & links[batch,I,ids]
    return ids, eligible, heard, np.where(heard[...,None],delta[batch,I,ids],0.)


def share(records, ids, heard, model):
    """Only the lower ID transmits a pair. Exclude the recipient's own baselines."""
    batch = np.arange(len(ids))[:,None,None]
    total = np.zeros((*model.shape,3,3))
    count = np.zeros_like(model)
    for b, other, seen, voltage in records:
        peer = other[batch,ids]
        use = (heard[...,None] & seen[batch,ids] & (ids[...,None]<peer)
               & (peer!=I[...,None]))
        bb = b[batch,ids]
        amp = voltage[batch,ids]
        jac = jacobian(bb, model)
        total += information(jac, use*amp**2).sum(-3)
        count += use.sum((-2,-1))
    return total, count

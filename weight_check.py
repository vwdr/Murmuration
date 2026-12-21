"""On-bank reliability diagnostic with a uniform prior over the ten templates."""
import numpy as np
from adaptive import BANK, measurements, update, CUT, fly
from adaptive_study import write
from flock_learning import EVIDENCE, temper


def run():
    # One independently randomized sky per release, paired across both rules.
    seeds = range(79000, 79320)
    truth = np.random.default_rng(871).integers(len(BANK), size=len(seeds))
    h, u, _ = fly('fixed_ensemble', seeds)
    w = np.zeros((len(seeds), 8, 10))
    for j, (radius, width) in enumerate(BANK):
        i = truth==j
        selected = np.array(seeds)[i]
        vis = measurements(h[i, :CUT+1], selected, radius, width)
        w[i], _ = update(h[i], u[i], selected, vis)
    y = np.eye(5)[truth//2, None, :]
    rows, brier = [], []
    for rule, weights in [('raw', w), ('tempered', temper(w))]:
        p = weights.reshape(len(w), 8, 5, 2).sum(-1)
        brier.append(((p-y)**2).sum(-1).mean(-1))
        confidence = p.max(-1)
        right = p.argmax(-1)==truth[:, None]//2
        print(rule, 'Brier', brier[-1].mean(), 'accuracy', right.mean(), 'confidence', confidence.mean())
        for j in range(2, 10):
            keep = (confidence>=j/10)&(confidence<((j+1)/10 if j<9 else 1.000001))
            if keep.any():
                rows.append(dict(rule=rule, low=j/10, count=keep.sum(),
                                 confidence=confidence[keep].mean(), accuracy=right[keep].mean()))
    delta = brier[1]-brier[0]
    sample = np.random.default_rng(875).choice(delta, size=(10000, len(delta)))
    print('Paired Brier change', delta.mean(), np.quantile(sample.mean(1), [.025, .975]))
    write(EVIDENCE/'reliability.csv', rows)
    np.savez_compressed(EVIDENCE/'local_weights.npz', truth=truth, w=w)


if __name__=='__main__':
    run()

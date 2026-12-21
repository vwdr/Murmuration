"""Post-hoc grid checks and local linear sensitivity after nuisance projection."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from radius import coords, predict
from memory_study import SKIES, STARTS, MODES, ROOT, CACHE, observing, write, CUT, sky_frame, D
from fourier_memory import coverage


def residual_norm(signal, size, radius):
    # Complex data with real parameters. Project out flux and width in R^(2N).
    def stack(a):
        return np.concatenate((a.real, a.imag), axis=-1)
    basis = np.stack([stack(signal), stack(size)], axis=-1)
    target = stack(radius)
    beta = np.linalg.pinv(basis)@target[..., None]
    return np.linalg.norm(target-(basis@beta)[..., 0], axis=-1)


def sensitivity(mid, target):
    q = coords(mid)
    def vis(r, width):
        return predict(r, q, width)
    dr = (vis(target+.001, 1.15)-vis(target-.001, 1.15))/.002
    dw = (vis(target, 1.16)-vis(target, 1.14))/.02
    return residual_norm(vis(target, 1.15), dw, dr)


def run():
    with np.load(CACHE/'trajectories.npz') as f:
        h, u = f['h'], f['u']
    mask = observing(u)
    n = len(MODES)*len(STARTS)
    h[n:] = sky_frame(h[n:], True)
    mid = D.baselines((h[:, 1:]+h[:, :-1])/2)
    contrasts = []
    idx = np.random.default_rng(482).integers(len(STARTS), size=(20000, len(STARTS)))
    def compare(metric, value):
        a = np.array(value).reshape(2, len(MODES), -1)
        delta = (a[:, 2]-a[:, 0]).mean(0)
        lo, hi = np.quantile(delta[idx].mean(1), [.025, .975])
        print(metric, a[:, 0].mean(), a[:, 2].mean(), delta.mean(), lo, hi)
        contrasts.append(dict(metric=metric, raw=a[:, 0].mean(), online=a[:, 2].mean(),
                              change=delta.mean(), low=lo, high=hi))
        return delta
    for scale in (.5, 1., 2.):
        dx = compare(f'cells_{scale}', [coverage(b[m]/scale) for b,m in zip(mid, mask)])
        if scale==1:
            cells = dx
    if np.ptp(mask[:, CUT:].sum((1, 2))) != 0:
        raise ValueError('Unequal numbers of observations')
    held = mid[:, CUT:][mask[:, CUT:]].reshape(len(mid), -1, 3)
    norms = np.concatenate([sensitivity(held[j*n:(j+1)*n], t) for j,t in enumerate(SKIES)])
    compare('profiled_derivative', norms)
    write(ROOT/'diagnostics.csv', contrasts)
    fits = np.load(ROOT/'fits.npz')['radius'].reshape(2, len(MODES), -1, 8)
    error = abs(fits-np.array(SKIES)[:, None, None, None]).mean((0, 3))*1000
    dy = error[2]-error[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout='constrained')
    ax.axhline(0, color='.65', lw=.8)
    ax.axvline(0, color='.65', lw=.8)
    ax.scatter(cells, dy, s=23, c='#205779', alpha=.8)
    worst = dy.argmax()
    print('Worst', STARTS[worst], cells[worst], dy[worst])
    ax.scatter(cells[worst], dy[worst], color='#b64b2f')
    ax.annotate(str(STARTS[worst]), (cells[worst], dy[worst]),
                xytext=(9,-3), textcoords='offset points')
    ax.spines[['top','right']].set_visible(False)
    ax.set(xlabel='Change in distinct Fourier cells', ylabel='Change in radius error (mas)')
    ax.margins(.12)
    fig.savefig(ROOT/'Coverage.png', dpi=180)


if __name__=='__main__':
    run()

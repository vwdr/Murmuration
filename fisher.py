"""Local Fisher design in radius (arcsec), flux (Jy) and source width scale."""
from functools import lru_cache
import numpy as np
import instrument as I
import dynamics as D
from adaptive import BANK

FLUX = .15
PRIOR = np.diag(np.array([.1, .10, .5])**-2)
# Midpoints of the three science exposures after the current scheduled burn.
TIMES = D.DT*np.array([1.5, 2.5, 3.5])


@lru_cache(None)
def bank():
    """Fine-grid complex derivatives. Use a separate model point per agent."""
    def spec(r, width):
        return I.fft(np.pad(I.lens(r*I.ARC, width), I.PIX*(I.PAD-1)//2))
    n = I.PIX*I.PAD
    grid = np.empty((len(BANK), n, n, 3), np.complex64)
    for j, (r, w) in enumerate(BANK):
        grid[j, ..., 0] = FLUX*(spec(r+.001,w)-spec(r-.001,w))/.002
        grid[j, ..., 1] = spec(r,w)
        grid[j, ..., 2] = FLUX*(spec(r,w+.01)-spec(r,w-.01))/.02
    return grid


def jacobian(b, model):
    grid = bank()
    xy = b[..., :2]*I.FIELD*I.PAD/I.WAVE + grid.shape[1]/2
    if xy.min()<0 or xy.max()>=grid.shape[1]-1:
        raise ValueError('Baseline outside Fisher bank')
    ij = np.floor(xy).astype(int)
    x, y = np.moveaxis(ij, -1, 0)
    dx, dy = np.moveaxis(xy-ij, -1, 0)
    j = model.reshape(*model.shape, *((1,)*(x.ndim-model.ndim)))
    lower = grid[j,y,x]*(1-dx[..., None])+grid[j,y,x+1]*dx[..., None]
    upper = grid[j,y+1,x]*(1-dx[..., None])+grid[j,y+1,x+1]*dx[..., None]
    return lower*(1-dy[..., None])+upper*dy[..., None]


def information(jac, ok):
    """Independent real and imaginary noise with standard deviation SIGMA each."""
    return np.einsum('...ki,...kj,...k->...ij', jac.conj(), jac, ok).real/I.SIGMA**2


def precision(f):
    """Reciprocal marginal radius variance, allowing flux and width to vary."""
    a, b, c = f[..., 0, 0], f[..., 0, 1], f[..., 0, 2]
    d, e, g = f[..., 1, 1], f[..., 1, 2], f[..., 2, 2]
    return a-(g*b*b-2*e*b*c+d*c*c)/(d*g-e*e)


def forecast(rel, ok, mass, commands, model, f, availability=None):
    t = TIMES[:, None, None]
    v = rel[..., None, None, :, 3:]
    dv = commands[..., None, None, :]*(D.THRUST*D.DT/mass[..., None, None, None, None])
    r = rel[..., None, None, :, :3]+v*t-dv*(t-D.DT/2)
    valid = ok[..., None, None, :] & (np.linalg.norm(r, axis=-1)<D.RANGE)
    if availability is not None:
        valid = valid*availability[..., None, :, :]
    jac = jacobian(r, model)
    # Sum exposures within one neighbor, then all available neighbors jointly.
    by_edge = information(jac.swapaxes(-3, -2), valid.swapaxes(-2, -1))
    change = by_edge.sum(-3)
    before = precision(f)[..., None]
    after = precision(f[..., None, :, :]+change)
    scale = (I.SIGMA/FLUX)**2/len(TIMES)
    joint = (after-before)*scale
    fixed = change[..., 0, 0]*scale
    individual = (precision(f[..., None, None, :, :]+by_edge)-before[..., None])*scale
    return joint, fixed, individual, 1000/np.sqrt(after)

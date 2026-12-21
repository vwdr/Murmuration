"""Per-station exposure density. The scheduler routes only completed local pairs."""
import numpy as np
import dynamics as D
import instrument as I
from adaptive import CUT

CELL = I.WAVE/I.FIELD
HALF = I.PIX//2
OFFSETS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def stencil(b):
    """Bilinear deposition and lookup on the unpadded Fourier grid."""
    xy = b[..., :2]/CELL+HALF
    base = np.floor(xy).astype(int)
    if base.min()<0 or base.max()>=2*HALF-1:
        raise ValueError('Exposure beyond memory grid')
    index = base[..., None, :]+OFFSETS
    weight = (1-abs(xy[..., None, :]-index)).prod(-1)
    return index[..., 0], index[..., 1], weight


def route(start, end, command):
    # Simulated packet routing. Selection uses only positions at exposure start.
    i = np.arange(D.N)[:, None]
    batch = np.arange(len(start))[:, None, None]
    distances = np.linalg.norm(start[:, :, None]-start[:, None], axis=-1)
    distances += np.eye(D.N)*1e10
    j = distances.argsort(-1)[..., :D.K]
    quiet = np.linalg.norm(command, axis=-1)<1e-10
    ok = (distances[batch, i, j]<D.RANGE)&quiet[..., None]&quiet[batch, j]
    mid = (start+end)/2
    return np.where(ok[..., None], mid[..., None, :]-mid[batch, j], 0.), ok


class Memory:
    def __init__(self, n, mode):
        if mode not in ('online', 'frozen', 'rotated'):
            raise ValueError(mode)
        self.mode = mode
        self.count = np.zeros((n, D.N, 2*HALF, 2*HALF), dtype=np.float32)

    def observe(self, start, end, command, k):
        if self.mode=='frozen' and k>=CUT:
            return
        b, ok = route(start, end, command)
        self.add(b, ok)

    def add(self, b, ok):
        batch, agent, neighbor = np.nonzero(ok)
        xy = b[batch, agent, neighbor, :2]
        if not len(xy):
            return
        if self.mode=='rotated':
            xy = xy[:, ::-1]*[-1, 1]
        for signed in (xy, -xy):
            x, y, weight = stencil(signed)
            np.add.at(self.count, (batch[:, None], agent[:, None], x, y), weight)

    def discount(self, forecast):
        x, y, w = stencil(forecast)
        axes = (1,)*(x.ndim-2)
        batch = np.arange(len(self.count)).reshape(-1, 1, *axes)
        agent = np.arange(D.N).reshape(1, -1, *axes)
        density = (self.count[batch, agent, x, y]*w).sum(-1)
        return .5+.5/(1+density)


def coverage(b):
    """Distinct nearest cells after folding conjugate samples, for evaluation only."""
    xy = np.rint(b[..., :2]/CELL).astype(int)
    flip = (xy[..., 0]<0)|((xy[..., 0]==0)&(xy[..., 1]<0))
    xy[flip] *= -1
    return len(np.unique(xy.reshape(-1, 2), axis=0))

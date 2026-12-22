"""Cross-check the narrow-field forward and adjoint operators with DUCC."""
import numpy as np
from ducc0 import wgridder, __version__
import instrument as I
from pathlib import Path

EPSILON = 1e-10
RELATIVE_LIMIT = 1e-8
CACHE = Path('runs/inverse')


def check():
    print('ducc0',__version__)
    with np.load(CACHE/'operators.npz') as reference:
        xy_m,sky,vis,linear,dirty = (reference[k] for k in ('xy_m','sky','vis','linear','dirty'))
    axis_rad = (np.arange(I.PIX)-I.PIX//2)*I.DX
    x,y = (np.exp(-2j*np.pi*np.outer(b/I.WAVE,axis_rad)) for b in xy_m.T)
    exact = ((y@sky)*x).sum(1)
    adjoint = ((y.conj().T*vis)@x.conj()).real/len(vis)
    geometry = dict(uvw=np.column_stack((xy_m,np.zeros(len(vis)))),freq=np.array([I.C/I.WAVE]),
                    pixsize_x=I.DX,pixsize_y=I.DX,epsilon=EPSILON,do_wgridding=False,nthreads=1)
    # DUCC indexes the east coordinate first. Our stored image is [north,east].
    forward = wgridder.dirty2vis(dirty=np.ascontiguousarray(sky.T),**geometry)[:,0]
    back = wgridder.vis2dirty(vis=vis[:,None],npix_x=I.PIX,npix_y=I.PIX,**geometry).T/len(vis)
    for stage,external,project,direct in [('forward',forward,linear,exact),('adjoint',back,dirty,adjoint)]:
        relative = np.linalg.norm(external-direct)/np.linalg.norm(direct)
        print(stage,'relative L2 vs direct, DUCC',relative,
              'bilinear',np.linalg.norm(project-direct)/np.linalg.norm(direct))
        assert relative < RELATIVE_LIMIT


if __name__=='__main__':
    check()

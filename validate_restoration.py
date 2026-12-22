"""Rebuild restored images with DUCC, Astropy and numerical PSF quadrature."""
from pathlib import Path
import numpy as np
from astropy.convolution import convolve_fft
from astropy.modeling.models import Gaussian2D
from ducc0 import wgridder
from scipy.optimize import brentq
import instrument as I

CACHE = Path('runs/missing')
REFERENCE = Path('runs/reliability')
ANGLES = 128
NODES = 48
EPS = 1e-10
TOL_PIX = 1e-10
LIMIT = 1e-6


def independent(model,uv,vis):
    geometry = dict(uvw=np.column_stack([uv*I.WAVE,np.zeros(len(vis))]),
                    freq=np.array([I.C/I.WAVE]),pixsize_x=I.DX,pixsize_y=I.DX,
                    do_wgridding=False,epsilon=EPS,nthreads=1)
    predicted = wgridder.dirty2vis(dirty=np.ascontiguousarray(model.T),**geometry)[:,0]
    residual = wgridder.vis2dirty(vis=(vis-predicted)[:,None],npix_x=I.PIX,npix_y=I.PIX,
                                 **geometry).T/len(vis)
    radians = 2*np.pi*I.DX*uv
    theta = np.arange(ANGLES)*2*np.pi/ANGLES
    projected = radians@np.array([np.cos(theta),np.sin(theta)])

    def profile(radius):
        return np.cos(radius*projected).mean()

    for r in np.arange(.05,I.PIX/4,.05):
        if profile(r)<=0:
            break
    else:
        raise ArithmeticError('No PSF zero')
    radius = brentq(profile,r-.05,r,xtol=TOL_PIX)
    nodes,weights = np.polynomial.legendre.leggauss(NODES)
    radii = (nodes+1)*radius/2
    area = np.pi*radius*np.dot(weights,radii*np.array([profile(t) for t in radii]))
    cov = np.linalg.inv(np.cov(np.vstack([radians,-radians]).T,bias=True))
    axis = np.arange(-I.PIX//2,I.PIX//2+1)
    kernel = Gaussian2D(cov_matrix=cov)(*np.meshgrid(axis,axis))
    return convolve_fft(model,kernel,normalize_kernel=False)+residual*kernel.sum()/area


if __name__=='__main__':
    cases = sorted(CACHE.glob('check-*.npz'))
    assert len(cases)==6
    for case in cases:
        with np.load(case) as inputs:
            external = independent(**inputs)
        with np.load(REFERENCE/case.name.replace('check-','beam-')) as saved:
            reference = saved['restored']
        start = I.PIX//2-len(reference)//2
        diff = external[start:start+len(reference),start:start+len(reference)]-reference
        relative = np.linalg.norm(diff)/np.linalg.norm(reference)
        print(case.stem,relative)
        assert relative<LIMIT

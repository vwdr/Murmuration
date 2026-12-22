"""Independent entropy reconstruction with eht-imaging operators and SciPy L-BFGS-B."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
from ehtim.imaging import imager_utils as eh
from ehtim.observing.obs_helpers import ftmatrix
import instrument as I

CACHE = Path('runs/reliability')
GRID = 17
PHOT_SIGMA_JY = .0075
ENTROPY_PER_JY = 50.
RELATIVE_LIMIT = 1e-4
OPTIONS = dict(ftol=1e-15,gtol=1e-10,maxiter=3000,maxls=60)
MIN_ROOT = 1e-15


def reconstruct(uv,vis,phot,step,sigma_rad):
    # EHT's descending coordinates and positive Fourier exponent cancel together.
    def pulse(u,v,psize,dom):
        assert dom=='F'
        return np.exp(-.5*sigma_rad**2*(u*u+v*v))

    matrix = ftmatrix(step*I.DX,GRID,GRID,np.vstack([uv,[0.,0.]]),pulse=pulse)
    measured = np.r_[vis,phot]
    sigma = np.r_[np.full(len(vis),I.SIGMA),PHOT_SIGMA_JY]
    prior = np.full(GRID**2,phot/GRID**2)

    def objective(root):
        flux = root**2*prior
        # EHT's simple entropy omits the linear term in generalized KL.
        chi = len(measured)*eh.chisq_vis(flux,matrix,measured,sigma)
        grad = len(measured)*eh.chisqgrad_vis(flux,matrix,measured,sigma)
        penalty = -eh.ssimple(flux,prior,phot,False)+(prior-flux).sum()
        derivative = -eh.ssimplegrad(flux,prior,phot,False)-1
        return chi+ENTROPY_PER_JY*penalty,2*root*prior*(grad+ENTROPY_PER_JY*derivative)

    optimum = minimize(objective,np.ones_like(prior),jac=True,method='L-BFGS-B',
                       bounds=[(MIN_ROOT,None)]*len(prior),options=OPTIONS)
    if not optimum.success:
        raise ArithmeticError(optimum.message)
    image = np.zeros((I.PIX,I.PIX))
    axis = (np.arange(GRID)-GRID//2)*step+I.PIX//2
    image[np.ix_(axis,axis)] = (optimum.x**2*prior).reshape(GRID,GRID)
    return gaussian_filter(image,sigma_rad/I.DX)


if __name__=='__main__':
    cases = sorted(CACHE.glob('eht-*.npz'))
    assert len(cases)==6
    for case in cases:
        with np.load(case) as ref:
            external = reconstruct(ref['uv'],ref['vis'],float(ref['phot']),int(ref['step']),float(ref['sigma_rad']))
            error = np.linalg.norm(external-ref['entropy'])/np.linalg.norm(ref['entropy'])
            print(case.stem,'relative L2',error)
            assert error<RELATIVE_LIMIT

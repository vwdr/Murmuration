"""Compare reconstructions on the same off-grid narrow-field observations."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
import instrument as I
from imaging_audit import exposures, coords, DRAWS
from imaging_solver import X_PIX, Y_PIX, SIGMA_RAD, MOTION_WEIGHTS
from inverse_flights import CACHE, STARTS, track

# Einstein angle [arcsec], source width multiplier, integrated flux [Jy].
SKIES = ((.66,1.35,.12),(.47,.8,.19))
PHOT_SIGMA_JY = .0075
PHOT_SEED = 814
NOISE_SCALES = (.25,1.)
ENTROPY_PER_JY = 50.
GRAD_TOL_PER_JY = 1e-6
MAX_NEWTON = 60
MAX_BACKTRACK = 32
LOOP_GAIN = .1
STOP_SIGMA = 2.
MAX_CLEAN = 2000
CENTER = I.PIX//2
AXIS_RAD = (np.arange(I.PIX)-CENTER)*I.DX
HALF = int(X_PIX.max())


def fourier(uv):
    """Separable DFT factors for rows indexed by (u,v) in wavelengths."""
    return tuple(np.exp(-2j*np.pi*np.outer(freq,AXIS_RAD)) for freq in uv.T)


def predict(basis,image):
    x,y = basis
    return ((y@image)*x).sum(1)


def observe(seed,layout,target):
    samples,gain,phase,noise = exposures(*track(seed,layout),seed)
    radius,width,flux_jy = SKIES[target]
    sky = flux_jy*I.lens(radius*I.ARC,width)
    signal = sum(w*predict(fourier(b/I.WAVE),sky) for w,b in zip(MOTION_WEIGHTS,samples,strict=True))
    phot = np.random.default_rng([seed,target,PHOT_SEED]).normal(flux_jy,PHOT_SIGMA_JY,DRAWS)
    return samples[1]/I.WAVE,sky,signal*gain*phase[:DRAWS],noise[:DRAWS],phot


def entropy(gram,rhs,reference_jy):
    """Solve Gf−b + α log(f/m) = 0 by damped Newton in log flux."""
    log_ratio = np.zeros(len(rhs))
    for _ in range(MAX_NEWTON):
        flux = reference_jy*np.exp(log_ratio)
        residual = gram@flux-rhs+ENTROPY_PER_JY*log_ratio
        if np.max(abs(residual)) < GRAD_TOL_PER_JY:
            return flux
        jac = gram*flux[None,:]+ENTROPY_PER_JY*np.eye(len(rhs))
        step = np.linalg.solve(jac,residual)
        for halve in range(MAX_BACKTRACK):
            trial = log_ratio-step*2.**(-halve)
            if trial.max()>np.log(np.finfo(float).max)/2:
                continue
            error = gram@(reference_jy*np.exp(trial))-rhs+ENTROPY_PER_JY*trial
            if np.linalg.norm(error)<np.linalg.norm(residual):
                log_ratio = trial
                break
        else:
            raise ArithmeticError('Entropy residual stalled')
    raise ArithmeticError('Entropy iteration limit')


def fit(matrix,vis,sigma_jy,phot_jy=None,ridge=1.):
    """Positive Gaussian coefficients with an optional noisy zero-spacing likelihood."""
    gram = (matrix.real.T@matrix.real+matrix.imag.T@matrix.imag)/sigma_jy**2
    rhs = (matrix.real.T@vis.real+matrix.imag.T@vis.imag)/sigma_jy**2
    power = gram.diagonal().mean()
    if phot_jy is not None:
        gram += PHOT_SIGMA_JY**-2
        rhs += phot_jy/PHOT_SIGMA_JY**2
    if ridge is None:
        if phot_jy is None or phot_jy<=0:
            raise ValueError('Entropy reference requires positive photometry')
        flux = entropy(gram,rhs,phot_jy/len(rhs))
    else:
        factor = np.linalg.cholesky(gram+ridge*power*np.eye(len(rhs)))
        flux,_ = nnls(factor.T,solve_triangular(factor,rhs,lower=True))
    if not np.isfinite(flux).all() or flux.sum()<=0:
        raise ArithmeticError('Invalid total flux')
    image = np.zeros((I.PIX,I.PIX))
    image[Y_PIX+CENTER,X_PIX+CENTER] = flux.reshape(X_PIX.shape)
    return gaussian_filter(image,SIGMA_RAD/I.DX)


def clean(uv,vis,sigma_jy,phot_jy=None):
    """Positive Högbom components in Jy, with no cyclic shifts or residual add-back."""
    grid = np.arange(-2*HALF,2*HALF+1)*I.DX
    x,y = (np.exp(2j*np.pi*np.outer(freq,grid)) for freq in uv.T)
    beam = (y.T@x).real/len(vis)
    width = 2*HALF+1
    crop = slice(HALF,HALF+width)
    residual = ((y[:,crop].T*vis)@x[:,crop]).real/len(vis)
    image = np.zeros((I.PIX,I.PIX))
    weight = 0. if phot_jy is None else (sigma_jy/PHOT_SIGMA_JY)**2
    if phot_jy is not None:
        # The Fourier response of a total-flux measurement is unity everywhere.
        beam = (beam*len(vis)+weight)/(len(vis)+weight)
        residual = (residual*len(vis)+weight*phot_jy)/(len(vis)+weight)
    threshold = STOP_SIGMA*sigma_jy/np.sqrt(len(vis)+weight)
    for iteration in range(MAX_CLEAN):
        row,col = np.unravel_index(residual.argmax(),residual.shape)
        peak = residual[row,col]
        if peak<=threshold:
            return image,iteration
        component = LOOP_GAIN*peak
        image[CENTER+row-HALF,CENTER+col-HALF] += component
        i,j = width-1-row,width-1-col
        residual -= component*beam[i:i+width,j:j+width]
    raise ArithmeticError('CLEAN iteration limit')


def export():
    uv,sky,signal,noise,_ = observe(STARTS[0],'original',0)
    vis = signal[0]+noise[0]
    linear = map_coordinates(I.fft(np.pad(sky,(I.PAD-1)*I.PIX//2)),coords(uv*I.WAVE),order=1)
    np.savez(CACHE/'operators.npz',xy_m=uv*I.WAVE,sky=sky,vis=vis,linear=linear,dirty=I.dirty(uv,vis))


if __name__=='__main__':
    export()

"""Parametric bootstrap of ridge images, with independent simulated truth for scoring."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import solve_triangular
from scipy.optimize import nnls
from scipy.stats import norm, spearmanr
import instrument as I
import dynamics as D
from inverse_bench import PHOT_SIGMA_JY, CENTER, fit, fourier, predict
from imaging_solver import operator, SIGMA_RAD, X_PIX, Y_PIX
from imaging_audit import write
from inverse_flights import LAYOUTS
from planning_images import RESTORE_SIGMA_ARCSEC, SUPPORT, GRID_STEP_PIX
from reliability import STARTS, TARGETS, CACHE, ROOT, conditions, station_errors

N_BOOT = 24
SIGMA_PIX = RESTORE_SIGMA_ARCSEC*I.ARC/I.DX
MASS = .90
BRIGHT_FRACTION = .1
Z = norm.ppf((1+MASS)/2)
REPLAY_ATOL_JY = 1e-11


def smooth(image):
    return gaussian_filter(image,SIGMA_PIX)[SUPPORT,SUPPORT]


def bootstrap(matrix,spectra,phot):
    """Reuse one ridge factor for the real observation and all bootstrap replicas."""
    gram = (matrix.conj().T@matrix).real
    weight = (I.SIGMA/PHOT_SIGMA_JY)**2
    factor = np.linalg.cholesky(gram+weight+np.eye(len(gram))*gram.diagonal().mean())
    rhs = (matrix.conj().T@spectra.T).real+weight*phot
    coeffs = solve_triangular(factor,rhs,lower=True)
    maps = []
    for rhs_jy in coeffs.T:
        pixels = np.zeros((I.PIX,I.PIX))
        pixels[CENTER+Y_PIX,CENTER+X_PIX] = nnls(factor.T,rhs_jy)[0].reshape(X_PIX.shape)
        maps.append(smooth(gaussian_filter(pixels,SIGMA_RAD/I.DX)))
    return np.stack(maps)


def replicate(seed,uv,vis,phot,mask,drift):
    matrix = operator(uv)
    estimate = fit(matrix,vis,I.SIGMA,phot)
    fringe = predict(fourier(uv),estimate)
    rng = np.random.default_rng([seed,831])
    voltages = np.stack([station_errors(rng.normal(size=(len(mask),D.N,2)),drift)[mask]
                         for _ in range(N_BOOT)])
    thermal = I.SIGMA*(rng.normal(size=voltages.shape)+1j*rng.normal(size=voltages.shape))
    totals = rng.normal(estimate.sum(),PHOT_SIGMA_JY,N_BOOT)
    maps = bootstrap(matrix,np.vstack([vis,voltages*fringe+thermal]),np.r_[phot,totals])
    np.testing.assert_allclose(maps[0],smooth(estimate),atol=REPLAY_ATOL_JY,rtol=0)
    return maps[0],maps[1:].std(axis=0,ddof=1)


def run():
    rows = []
    for seed in STARTS:
        for layout in LAYOUTS:
            for target,drift,uv,vis,phot,sky,mask in conditions(seed,layout):
                estimate,std = replicate(seed,uv,vis,phot,mask,drift)
                truth = smooth(sky)
                error = abs(estimate-truth)
                bright = truth>=BRIGHT_FRACTION*truth.max()
                covered = error<=Z*std
                assert np.isfinite(std).all() and std.min()>0
                rows.append(dict(seed=seed,layout=layout,target=target,drift=int(drift),
                                 coverage=covered.mean(),bright=covered[bright].mean(),
                                 rank=spearmanr(std.ravel(),error.ravel()).statistic,
                                 rms_ujy=1e6*np.sqrt(np.mean(error**2)),std_ujy=1e6*std.mean()))
                np.savez_compressed(CACHE/f'{seed}-{layout}-{target}-{int(drift)}.npz',
                                    truth=truth,estimate=estimate,std=std)
                if seed==STARTS[0] and drift:
                    entropy = fit(operator(uv),vis,I.SIGMA,phot,None)
                    np.savez(CACHE/f'eht-{layout}-{target}.npz',uv=uv,vis=vis,phot=phot,entropy=entropy,
                             step=GRID_STEP_PIX,sigma_rad=SIGMA_RAD)
        print(seed,len(rows))
    write(ROOT/'coverage.csv',rows)
    for target in TARGETS:
        for drift in (0,1):
            subset = [r for r in rows if r['target']==target and r['drift']==drift]
            print(target,drift,{k:round(float(np.mean([r[k] for r in subset])),4)
                                for k in ('coverage','bright','rank','rms_ujy','std_ujy')})


if __name__=='__main__':
    run()

"""Conditional entropy covariance and repeated observations of the same flight."""
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import gaussian_filter1d
import instrument as I
import dynamics as D
from imaging_audit import exposures, observing, SPLIT, write
from imaging_solver import operator, SIGMA_RAD
from inverse_bench import (PHOT_SIGMA_JY, ENTROPY_PER_JY, entropy, predict, fourier,
                           CENTER, MOTION_WEIGHTS, fit)
from inverse_flights import track, LAYOUTS
from planning_images import AXIS_PIX, SUPPORT
from reliability import STARTS, TARGETS, FLUX_JY, station_errors, sky
from reliability_maps import Z, BRIGHT_FRACTION, SIGMA_PIX, smooth

ROOT = Path('evidence/missing')
CACHE = Path('runs/missing')
REPEATS = 16
SEEDS = STARTS[:8]
ATOL_JY = 1e-11
IDENTITY = np.eye(len(AXIS_PIX)**2)


def dictionary():
    impulses = np.eye(I.PIX)[:,CENTER+AXIS_PIX]
    atoms = gaussian_filter1d(impulses,SIGMA_RAD/I.DX,axis=0)
    restored = gaussian_filter1d(atoms,SIGMA_PIX,axis=0)[SUPPORT]
    return np.kron(restored,restored)


RESTORE = dictionary()
METRIC = RESTORE.T@RESTORE


def information(matrix):
    return (matrix.conj().T@matrix).real/I.SIGMA**2


def posterior(gram,flux):
    """Inverse curvature in Jy², scaled to avoid division by faint components."""
    scale = np.sqrt(flux/ENTROPY_PER_JY)
    factor = cho_factor(IDENTITY+scale[:,None]*gram*scale)
    return scale[:,None]*cho_solve(factor,IDENTITY)*scale


def estimate(matrix,vis,phot):
    gram = information(matrix)+PHOT_SIGMA_JY**-2
    rhs = (matrix.conj().T@vis).real/I.SIGMA**2+phot/PHOT_SIGMA_JY**2
    return entropy(gram,rhs,phot/len(gram))


def experiment(seed,layout,target):
    path,commands,gains = track(seed,layout)
    samples,gain,_,_ = exposures(path,commands,gains,seed)
    mask = observing(commands[None])[0,SPLIT:]
    matrix = operator(samples[1]/I.WAVE)
    reference = sky(target)
    truth = smooth(reference).ravel()
    fringe = gain*sum(w*predict(fourier(b/I.WAVE),reference)
                      for b,w in zip(samples,MOTION_WEIGHTS,strict=True))
    rng = np.random.default_rng([seed,914])
    voltages = np.stack([station_errors(rng.normal(size=(len(mask),D.N,2)),True)[mask]
                         for _ in range(REPEATS)])
    vis = fringe*voltages+I.SIGMA*(rng.normal(size=voltages.shape)+1j*rng.normal(size=voltages.shape))
    phot = rng.normal(FLUX_JY,PHOT_SIGMA_JY,REPEATS)
    gram = information(matrix)+PHOT_SIGMA_JY**-2
    rhs = (vis@matrix.conj()).real/I.SIGMA**2+phot[:,None]/PHOT_SIGMA_JY**2
    flux = np.stack([entropy(gram,b,f/len(gram)) for b,f in zip(rhs,phot,strict=True)])
    maps = flux@RESTORE.T
    np.testing.assert_allclose(maps[0],smooth(fit(matrix,vis[0],I.SIGMA,phot[0],None)).ravel(),
                               rtol=0,atol=ATOL_JY)
    covariance = posterior(gram,flux[0])
    std = np.sqrt(((RESTORE@covariance)*RESTORE).sum(1))
    variance = maps.var(axis=0,ddof=1)
    # Remove the variance of the sample mean from the estimated squared bias.
    bias2 = (maps.mean(0)-truth)**2-variance/REPEATS
    mse = ((maps-truth)**2).mean(0)
    np.testing.assert_allclose(mse,bias2+variance,atol=ATOL_JY**2,rtol=1e-10)
    bright = truth>=BRIGHT_FRACTION*truth.max()
    coverage = abs(maps[0]-truth)<=Z*std
    side = int(np.sqrt(len(truth)))
    np.savez_compressed(CACHE/f'{seed}-{layout}-{target}.npz',**{
        name:field.reshape(side,side) for name,field in zip(
        ('truth','estimate','std','scatter','bias'),(truth,maps[0],std,np.sqrt(variance),maps.mean(0)-truth),strict=True)})
    return dict(seed=seed,layout=layout,target=target,mse_ujy2=1e12*mse.mean(),
                bias2_ujy2=1e12*bias2.mean(),variance_ujy2=1e12*variance.mean(),
                coverage=coverage.mean(),bright=coverage[bright].mean())


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    rows = []
    for seed in SEEDS:
        for layout in LAYOUTS:
            for target in TARGETS:
                rows.append(experiment(seed,layout,target))
        print(seed,len(rows))
    write(ROOT/'entropy.csv',rows)

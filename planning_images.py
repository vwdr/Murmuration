"""Reconstruct sky brightness without fitting a lens template."""
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
import instrument as I
import dynamics as D
from adaptive_repeat import draw
from radius import coords, predict
from planning_study import ROOT, CACHE, WIDTH_SCALE, RADII_ARCSEC, STARTS, CUT, observing, sky_frame, write

GRID_STEP_PIX = 4
GRID_HALF = 8
BASIS_SIGMA_ARCSEC = .065
RESTORE_SIGMA_ARCSEC = .10
RIDGE_FRACTION = .01
FLUX_JY = .15
HALF_CROP_PIX = 35
AXIS_PIX = np.arange(-GRID_HALF,GRID_HALF+1)*GRID_STEP_PIX
X_PIX,Y_PIX = np.meshgrid(AXIS_PIX,AXIS_PIX)
CENTERS_RAD = np.column_stack((X_PIX.ravel(),Y_PIX.ravel()))*I.DX
SUPPORT = slice(I.PIX//2-HALF_CROP_PIX,I.PIX//2+HALF_CROP_PIX+1)


def reconstruct(uv, vis_jy):
    """Nonnegative ridge fit of circular Gaussian flux components to complex visibilities."""
    sigma_rad = BASIS_SIGMA_ARCSEC*I.ARC
    envelope = np.exp(-2*np.pi**2*sigma_rad**2*(uv**2).sum(-1))
    design = envelope[:,None]*np.exp(-2j*np.pi*(uv@CENTERS_RAD.T))
    normal = design.real.T@design.real+design.imag.T@design.imag
    rhs = design.real.T@vis_jy.real+design.imag.T@vis_jy.imag
    normal += np.eye(len(rhs))*RIDGE_FRACTION*np.mean(normal.diagonal())
    # Cholesky compression gives an equivalent constrained least-squares problem.
    factor = np.linalg.cholesky(normal)
    flux_jy,_ = nnls(factor.T,np.linalg.solve(factor,rhs))
    sky_jy = np.zeros((I.PIX,I.PIX))
    sky_jy[Y_PIX+I.PIX//2,X_PIX+I.PIX//2] = flux_jy.reshape(X_PIX.shape)
    return gaussian_filter(sky_jy,sigma_rad/I.DX)


def restored(image):
    """Return common-resolution dimensionless morphology on a fixed sky crop."""
    crop = gaussian_filter(image,RESTORE_SIGMA_ARCSEC*I.ARC/I.DX)[SUPPORT,SUPPORT]
    norm = np.linalg.norm(crop)
    if not np.isfinite(norm) or norm==0:
        raise ArithmeticError('Undefined image normalization')
    return crop/norm


def observe(orbit,commands,gains,seed,radius_arcsec,width=WIDTH_SCALE,window=slice(None)):
    """Use exactly the first held noise draw and motion average from the radius fit."""
    baseline_m = D.baselines(orbit[None,CUT:])[0]
    mid_m = (baseline_m[1:]+baseline_m[:-1])/2
    edge = predict(radius_arcsec,coords(baseline_m),width)
    middle = predict(radius_arcsec,coords(mid_m),width)
    phase,noise = draw(seed-STARTS.start,STARTS.start)
    vis_jy = phase[0]*gains*FLUX_JY*(edge[1:]+4*middle+edge[:-1])/6+noise[0]
    mask = observing(commands[None])[0,CUT:]
    mask &= np.isin(np.arange(len(mask)),np.arange(len(mask))[window])[:,None]
    return mid_m[mask,:2]/I.WAVE,vis_jy[mask]


def run():
    with open(ROOT/'trials.csv') as stream:
        trials = list(csv.DictReader(stream))
    scores = []
    for radius in RADII_ARCSEC:
        truth = restored(I.lens(radius*I.ARC,WIDTH_SCALE))
        with np.load(CACHE/f'{radius}.npz') as archive:
            orbit,commands,gains = (archive[key] for key in ('orbit','commands','gains'))
        subset = [trial for trial in trials if float(trial['radius_arcsec'])==radius]
        for j,trial in enumerate(subset):
            uv,vis = observe(sky_frame(orbit[j],int(trial['angle_deg'])==90),commands[j],
                             gains[j],int(trial['start']),radius)
            dirty = restored(I.dirty(uv,vis))
            reconstruction = restored(reconstruct(uv,vis))
            meta = {key:trial[key] for key in ('radius_arcsec','angle_deg','burst','policy','start')}
            scores.append(dict(**meta,dirty_error=np.linalg.norm(dirty-truth),
                               image_error=np.linalg.norm(reconstruction-truth)))
            if j<3*len(STARTS) and int(trial['start'])==STARTS.start:
                np.savez(CACHE/f"{radius}-{trial['policy']}.npz",truth=truth,dirty=dirty,
                         reconstruction=reconstruction)
        print('Scored images',len(scores))
    write(ROOT/'images.csv',scores)


if __name__=='__main__':
    run()

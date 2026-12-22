"""Unfamiliar skies on fresh, fixed-policy releases with paired station errors."""
from pathlib import Path
import numpy as np
import instrument as I
import dynamics as D
from imaging_audit import SPLIT, observing, exposures
from inverse_bench import AXIS_RAD, MOTION_WEIGHTS, PHOT_SIGMA_JY, predict, fourier
from inverse_flights import run, track

ROOT = Path('evidence/reliability')
CACHE = Path('runs/reliability')
STARTS = np.arange(115000,115024)
TARGETS = ('arc','binary','jet')
FLUX_JY = .15
PATH_RMS_M = 50e-6
LOG_GAIN_RMS = .05
CORRELATION_SEC = 450.
# Angles in arcsec. Jet knots are a brightness phantom, not a plasma evolution model.
LENS_ARCSEC = .59
ARC_SOURCE = (.19,.08,.058,.036)
BINARY = ((-.32,.17,.038,.038,1.),(.19,-.14,.049,.049,.6))
JET = ((-.33,-.25,.055,.044,1.),(-.08,-.08,.16,.055,.35),
       (.24,.13,.24,.09,.22),(.54,.32,.09,.061,.30))
JET_ANGLE_RAD = .58


def sky(target):
    """Integrated Jy per pixel on a flat tangent plane."""
    x,y = np.meshgrid(AXIS_RAD/I.ARC,AXIS_RAD/I.ARC)
    if target=='arc':
        scale = 1-LENS_ARCSEC**2/np.maximum(x*x+y*y,(I.DX/I.ARC)**2)
        x,y = x*scale,y*scale
        components,angle = ((*ARC_SOURCE,1.),),0.
    elif target=='binary':
        components,angle = BINARY,0.
    elif target=='jet':
        components,angle = JET,JET_ANGLE_RAD
    else:
        raise ValueError(target)
    image = np.zeros_like(x)
    for east,north,major,minor,peak in components:
        dx,dy = x-east,y-north
        a = dx*np.cos(angle)+dy*np.sin(angle)
        b = dy*np.cos(angle)-dx*np.sin(angle)
        image += peak*np.exp(-.5*((a/major)**2+(b/minor)**2))
    if target=='arc':
        image[I.PIX//2,I.PIX//2] = 0.
    return FLUX_JY*image/image.sum()


def station_errors(innovations,drift):
    """Unit-mean lognormal voltage and differential path phasors per baseline."""
    rho = np.exp(-D.DT/CORRELATION_SEC) if drift else 0.
    state = innovations.copy()
    for k in range(1,len(state)):
        state[k] = rho*state[k-1]+np.sqrt(1-rho**2)*state[k]
    path,amplitude = state.T.swapaxes(1,2)
    voltage = np.exp(2j*np.pi*path*PATH_RMS_M/I.WAVE)
    if drift:
        voltage *= np.exp(LOG_GAIN_RMS*amplitude-.5*LOG_GAIN_RMS**2)
    return voltage[:,D.I]*voltage[:,D.J].conj()


def conditions(seed,layout):
    path,commands,gains = track(seed,layout)
    samples,gain,_,_ = exposures(path,commands,gains,seed)
    mask = observing(commands[None])[0,SPLIT:]
    rng = np.random.default_rng([seed,705])
    innovations = rng.normal(size=(len(mask),D.N,2))
    noise = I.SIGMA*(rng.normal(size=mask.shape)+1j*rng.normal(size=mask.shape))
    bases = [fourier(b/I.WAVE) for b in samples]
    for target in TARGETS:
        truth = sky(target)
        signal = gain*sum(w*predict(b,truth) for w,b in zip(MOTION_WEIGHTS,bases,strict=True))
        phot = FLUX_JY+rng.normal(scale=PHOT_SIGMA_JY)
        for drift in (False,True):
            vis = signal*station_errors(innovations,drift)[mask]+noise[mask]
            yield target,drift,samples[1]/I.WAVE,vis,phot,truth,mask


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    run(STARTS,ROOT)

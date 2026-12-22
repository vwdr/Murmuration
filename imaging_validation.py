"""Evaluate the pilot-selected penalty on frozen short and long flights."""
import numpy as np
from scipy.ndimage import map_coordinates
import instrument as I
from imaging_audit import (ROOT,HELD,TARGETS,DRAWS,frozen,exposures,source,score,write,
                           sky,coords,FLUX_JY)
from imaging_held import POLICIES
from imaging_solver import design,solve

SELECTED = 'ridge100'
PROBE_RADIUS_M = np.arange(25.,1225.,50.)
PROBE_ANGLE_RAD = np.arange(32)*np.pi/32
PROBES_M = (PROBE_RADIUS_M[:,None,None]*np.stack(
    [np.cos(PROBE_ANGLE_RAD),np.sin(PROBE_ANGLE_RAD)],-1)).reshape(-1,2)
PROBE_COORDS = coords(PROBES_M)


def metrics(image,target):
    """Morphology, flux, and prediction error on a common noiseless polar grid."""
    spectrum = I.fft(np.pad(image,(I.PAD-1)*I.PIX//2))
    residual = map_coordinates(spectrum-FLUX_JY*sky(target)[1],PROBE_COORDS,order=1)
    return score(image,target),image.sum(),abs(image.sum()-FLUX_JY),1000*np.sqrt(np.mean(abs(residual)**2))


def run():
    rows = []
    for policy in POLICIES:
        for seed in HELD:
            samples,gain,phase,noise = exposures(*frozen(seed,policy),seed)
            for integrated in (False,True):
                matrix = design(samples,gain,integrated)
                for target in range(len(TARGETS)):
                    signal = gain*source(samples,target)
                    vis = np.vstack([signal,signal*phase[:DRAWS]+noise[:DRAWS]])
                    for penalty in ('legacy',SELECTED):
                        estimates = list(solve(matrix,vis,penalty))
                        clean = score(estimates[0],target)
                        error,flux,absolute,probe = np.mean([metrics(m,target) for m in estimates[1:]],0)
                        rows.append(dict(start=seed,policy=policy,target=target,
                                         integrated=int(integrated),penalty=penalty,clean=clean,
                                         full=error,flux_jy=flux,abs_flux_jy=absolute,probe_mjy=probe))
        print(policy,'complete')
    write(ROOT/'inverse.csv',rows)
    for integrated in (0,1):
        for penalty in ('legacy',SELECTED):
            subset = [r for r in rows if r['integrated']==integrated and r['penalty']==penalty]
            print(integrated,penalty,{k:float(np.mean([r[k] for r in subset]))
                                      for k in ('clean','full','flux_jy','abs_flux_jy','probe_mjy')})


if __name__=='__main__':
    run()

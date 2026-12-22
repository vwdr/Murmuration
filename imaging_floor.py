"""Truth-space representability and in-dictionary recovery on the same baselines."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
import instrument as I
from planning_images import AXIS_PIX,RESTORE_SIGMA_ARCSEC,SUPPORT,restored
from imaging_audit import ROOT,TARGETS,HELD,FLUX_JY,sky,exposures,frozen,write
from imaging_held import POLICIES
from imaging_solver import SIGMA_RAD,design,solve

RANK_TOL = 1e-6


def projection(target):
    """Project restored truth onto the positive cone of restored basis images."""
    impulse = np.eye(I.PIX)[:,I.PIX//2+AXIS_PIX]
    beam = gaussian_filter1d(impulse,SIGMA_RAD/I.DX,axis=0)
    axis = gaussian_filter1d(beam,RESTORE_SIGMA_ARCSEC*I.ARC/I.DX,axis=0)[SUPPORT]
    dictionary = np.kron(axis,axis)
    flux,_ = nnls(dictionary,sky(target)[0].ravel())
    flux *= FLUX_JY/flux.sum()
    image = (dictionary@flux).reshape(sky(target)[0].shape)
    image /= np.linalg.norm(image)
    return flux,image,np.linalg.norm(image-sky(target)[0])


def run():
    projections = [projection(t) for t in range(len(TARGETS))]
    print('Best representable errors',[float(p[2]) for p in projections])
    rows = []
    for policy in POLICIES:
        for seed in HELD:
            samples,gain,_,_ = exposures(*frozen(seed,policy),seed)
            matrix = design(samples,gain,False)
            singular = np.linalg.svd(np.vstack([matrix.real,matrix.imag]),compute_uv=False)
            for target,(flux,image,floor) in enumerate(projections):
                noiseless = (matrix@flux)[None]
                recovered = next(solve(matrix,noiseless,'legacy'))
                rows.append(dict(start=seed,policy=policy,target=target,floor=floor,
                                 matched_error=np.linalg.norm(restored(recovered)-image),
                                 rank=int((singular>RANK_TOL*singular[0]).sum())))
    write(ROOT/'floor.csv',rows)
    print('Mean matched error',np.mean([r['matched_error'] for r in rows]))


if __name__=='__main__':
    run()

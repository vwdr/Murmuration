"""Compare penalties on the same Gaussian dictionary using identical complex samples."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
import instrument as I
from planning_images import (BASIS_SIGMA_ARCSEC,CENTERS_RAD,X_PIX,Y_PIX,RIDGE_FRACTION,
                             FLUX_JY,reconstruct)
from imaging_audit import (ROOT,PILOT,TARGETS,DRAWS,REPLAY_TOL,frozen,exposures,
                           source,score,write)

# (ridge fraction, linear positivity penalty in column noise units)
PENALTIES = {'legacy':(RIDGE_FRACTION,0.),'ridge10':(.1,0.),'ridge100':(1.,0.),
             'ridge1000':(10.,0.),'sparse25':(RIDGE_FRACTION,.25),
             'sparse50':(RIDGE_FRACTION,.50),'sparse75':(RIDGE_FRACTION,.75)}
MOTION_WEIGHTS = np.array([1.,4.,1.])/6
SIGMA_RAD = BASIS_SIGMA_ARCSEC*I.ARC


def operator(uv):
    envelope = np.exp(-2*np.pi**2*SIGMA_RAD**2*(uv**2).sum(-1))
    return envelope[:,None]*np.exp(-2j*np.pi*(uv@CENTERS_RAD.T))


def design(samples_m,gain,integrated):
    """Complex forward matrix with optional known pointing and Simpson exposure response."""
    if not integrated:
        return operator(samples_m[1]/I.WAVE)
    return gain[:,None]*sum(w*operator(b/I.WAVE) for w,b in zip(MOTION_WEIGHTS,samples_m,strict=True))


def solve(matrix,vis_jy,penalty):
    """Minimize 0.5||Ax−v||² + 0.5 λ||x||² + τ·x for x ≥ 0, in Jy."""
    ridge,linear = PENALTIES[penalty]
    normal = matrix.real.T@matrix.real+matrix.imag.T@matrix.imag
    power = normal.diagonal().copy()
    normal += np.eye(len(power))*ridge*power.mean()
    factor = np.linalg.cholesky(normal)
    rhs = matrix.real.T@vis_jy.real.T+matrix.imag.T@vis_jy.imag.T
    # The linear cost shifts the RHS because component fluxes are nonnegative.
    rhs -= linear*I.SIGMA*np.sqrt(power[:,None])
    compressed = solve_triangular(factor,rhs,lower=True)
    for column in compressed.T:
        flux,_ = nnls(factor.T,column)
        if not np.isfinite(flux).all() or flux.sum()<=0:
            raise ArithmeticError(f'No positive image flux under {penalty}')
        image = np.zeros((I.PIX,I.PIX))
        image[Y_PIX+I.PIX//2,X_PIX+I.PIX//2] = flux.reshape(X_PIX.shape)
        yield gaussian_filter(image,SIGMA_RAD/I.DX)


def pilot():
    rows = []
    for seed in PILOT:
        samples,gain,phase,noise = exposures(*frozen(seed,'short'),seed)
        matrix = design(samples,gain,False)
        for target in range(len(TARGETS)):
            vis = source(samples,target)*gain*phase[:DRAWS]+noise[:DRAWS]
            for name in PENALTIES:
                maps = list(solve(matrix,vis,name))
                if name=='legacy':
                    np.testing.assert_allclose(maps[0],reconstruct(samples[1]/I.WAVE,vis[0]),
                                               atol=REPLAY_TOL,rtol=0)
                rows.append(dict(start=seed,target=target,penalty=name,
                                 error=np.mean([score(image,target) for image in maps]),
                                 flux_error_jy=np.mean([abs(image.sum()-FLUX_JY) for image in maps])))
    write(ROOT/'penalties.csv',rows)
    for name in PENALTIES:
        subset = [row for row in rows if row['penalty']==name]
        print(name,*[float(np.mean([r[k] for r in subset])) for k in ('error','flux_error_jy')])


if __name__=='__main__':
    pilot()

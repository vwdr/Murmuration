"""Construct equal-flux positive skies indistinguishable on one integrated flight."""
import numpy as np
import instrument as I
from imaging_audit import exposures, write
from inverse_bench import CENTER, MOTION_WEIGHTS, fourier, predict
from inverse_flights import track, LAYOUTS
from reliability import FLUX_JY
from reliability_maps import smooth
from missing_entropy import ROOT, CACHE, SEEDS

HALO_SIGMA_ARCSEC = .35
AXIS = CENTER+np.arange(-42,43,2)
NULL_TOL_JY = 1e-12


def responses(seed,layout):
    samples,gain,_,_ = exposures(*track(seed,layout),seed)
    return [(w*gain,fourier(b/I.WAVE)) for w,b in zip(MOTION_WEIGHTS,samples,strict=True)]


def ambiguous(seed,layout):
    basis = responses(seed,layout)
    matrix = sum(g[:,None]*(y[:,AXIS,None]*x[:,None,AXIS]).reshape(len(x),-1)
                 for g,(x,y) in basis)
    constraints = np.vstack([np.ones(matrix.shape[1]),matrix.real,matrix.imag])
    q,_ = np.linalg.qr(constraints.T,mode='reduced')
    # Project a central Gaussian halo off the measured real row space.
    axis = (AXIS-CENTER)*I.DX/I.ARC
    halo = np.exp(-.5*(axis/HALO_SIGMA_ARCSEC)**2)
    template = np.outer(halo,halo).ravel()
    invisible = template-q@(q.T@template)
    # A smooth template can lie almost entirely in the row space. Reorthogonalize
    # before normalizing the two faint lobes to the target flux.
    invisible -= q@(q.T@invisible)
    skies = []
    for sign in (1,-1):
        image = np.zeros((I.PIX,I.PIX))
        image[np.ix_(AXIS,AXIS)] = np.maximum(sign*invisible,0).reshape(len(AXIS),-1)
        skies.append(image*FLUX_JY/image.sum())
    return skies


def run():
    rows = []
    for seed in SEEDS:
        for i,layout in enumerate(LAYOUTS):
            left,right = ambiguous(seed,layout)
            def discrepancy(observation):
                return sum(g*predict(b,left-right) for g,b in responses(seed,observation))
            matched = discrepancy(layout)
            other = discrepancy(LAYOUTS[1-i])
            assert abs(matched).max()<NULL_TOL_JY
            rows.append(dict(seed=seed,layout=layout,max_jy=abs(matched).max(),
                             other_snr=np.linalg.norm(other)/I.SIGMA,
                             rms_ujy=1e6*np.sqrt(np.mean(smooth(left-right)**2))))
            np.savez(CACHE/f'null-{seed}-{layout}.npz',left=left,right=right)
    write(ROOT/'modes.csv',rows)
    print('maximum Jy',max(r['max_jy'] for r in rows),'median alternate SNR',
          np.median([r['other_snr'] for r in rows]))


if __name__=='__main__':
    run()

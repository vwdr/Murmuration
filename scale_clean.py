"""Positive multiscale matching pursuit with a residual in restoring-beam units."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.special import j0, j1
from scipy.signal import fftconvolve
import instrument as I
from inverse_bench import HALF, CENTER, LOOP_GAIN, MAX_CLEAN, PHOT_SIGMA_JY, STOP_SIGMA, fourier, predict
from reliability import STARTS, conditions, ROOT, CACHE
from inverse_flights import LAYOUTS
from imaging_audit import write

SCALES_PIX = (0.,1.5,4.)
KERNEL_SIGMA = 4
WIDTH = 2*HALF+1
FIELD = slice(CENTER-HALF,CENTER+HALF+1)
NATIVE_RADIUS_PIX = 2*HALF
ROOT_TOL_PIX = 1e-10
RADIAL_STEP_PIX = .1
RESIDUAL_TOL_JY = 1e-10


def geometry(uv,scales=SCALES_PIX):
    """Discrete Gaussian atom responses and all scale-to-scale dirty beams."""
    grid = np.arange(-2*HALF,2*HALF+1)
    x,y = (np.exp(2j*np.pi*np.outer(freq,grid*I.DX)) for freq in uv.T)
    weight = (I.SIGMA/PHOT_SIGMA_JY)**2
    responses = []
    for sigma in scales:
        kernel = np.zeros(len(grid))
        kernel[2*HALF] = 1
        if sigma:
            kernel = gaussian_filter(kernel,sigma,truncate=KERNEL_SIGMA)
        responses.append(((x@kernel)*(y@kernel)).real)
    beams = np.empty((len(scales),len(scales),len(grid),len(grid)))
    for i,a in enumerate(responses):
        for j in range(i+1):
            beams[i,j] = beams[j,i] = ((y.T*(a*responses[j]))@x).real+weight
    return x,y,np.array(responses),beams,weight


def deconvolve(geom,vis,phot,scales=SCALES_PIX):
    """Select the largest positive noise-normalized matched response at each step."""
    x,y,responses,beams,weight = geom
    crop = slice(HALF,HALF+WIDTH)
    n = len(scales)
    power = beams[np.arange(n),np.arange(n),2*HALF,2*HALF]
    residual = np.stack([((y[:,crop].T*(vis*a))@x[:,crop]).real+weight*phot
                         for a in responses[:n]])
    components = np.zeros((n,I.PIX,I.PIX))
    counts = np.zeros(n,int)
    for _ in range(MAX_CLEAN):
        significance = residual/(I.SIGMA*np.sqrt(power[:,None,None]))
        level,row,col = np.unravel_index(significance.argmax(),significance.shape)
        if significance[level,row,col]<=STOP_SIGMA:
            break
        flux = LOOP_GAIN*residual[level,row,col]/power[level]
        components[level,CENTER+row-HALF,CENTER+col-HALF] += flux
        counts[level] += 1
        i,j = WIDTH-1-row,WIDTH-1-col
        residual -= flux*beams[:n,level,i:i+WIDTH,j:j+WIDTH]
    else:
        raise ArithmeticError('Multiscale limit')
    model = sum(gaussian_filter(layer,sigma,truncate=KERNEL_SIGMA) for layer,sigma in zip(components,scales,strict=True))
    return model,counts,residual[0]


def restoration(uv):
    """Use the first null of the continuous azimuthal mean PSF, excluding photometry."""
    freq = 2*np.pi*I.DX*np.linalg.norm(uv,axis=1)

    def profile(radius):
        return j0(freq*radius).mean()

    for upper in np.arange(RADIAL_STEP_PIX,NATIVE_RADIUS_PIX,RADIAL_STEP_PIX):
        if profile(upper)<=0:
            break
    else:
        raise ArithmeticError('Unbounded central beam')
    null = brentq(profile,upper-RADIAL_STEP_PIX,upper,xtol=ROOT_TOL_PIX)
    # The integral of r J0(kr) from zero to R is R J1(kR)/k.
    z = freq*null
    area = np.divide(j1(z),z,out=np.full_like(z,.5),where=z!=0)
    dirty_area = 2*np.pi*null**2*area.mean()
    grid = np.arange(-NATIVE_RADIUS_PIX,NATIVE_RADIUS_PIX+1)
    x,y = np.meshgrid(grid,grid)
    precision = (2*np.pi*I.DX)**2*(uv.T@uv)/len(uv)
    beam = np.exp(-.5*(precision[0,0]*x*x+2*precision[0,1]*x*y+precision[1,1]*y*y))
    return beam,beam.sum()/dirty_area,null


def run():
    rows = []
    for seed in STARTS:
        for layout in LAYOUTS:
            geom = None
            for target,drift,uv,vis,phot,sky,_ in conditions(seed,layout):
                if not drift:
                    continue
                if geom is None:
                    geom = geometry(uv)
                    basis = fourier(uv)
                    beam,ratio,null = restoration(uv)
                truth = fftconvolve(sky,beam,mode='same')[FIELD,FIELD]
                for scales in [(0.,),SCALES_PIX]:
                    model,counts,gradient = deconvolve(geom,vis,phot,scales)
                    # A photometric residual is a global constraint, not a sky pedestal.
                    residual = (gradient-geom[-1]*(phot-model.sum()))/len(vis)
                    x,y = basis
                    direct = ((y[:,FIELD].conj().T*(vis-predict(basis,model)))@x[:,FIELD].conj()).real/len(vis)
                    np.testing.assert_allclose(residual,direct,atol=RESIDUAL_TOL_JY,rtol=0)
                    smooth = fftconvolve(model,beam,mode='same')[FIELD,FIELD]
                    restored = smooth+ratio*residual
                    errors = [np.linalg.norm(image-truth)/np.linalg.norm(truth)
                              for image in (smooth,smooth+residual,restored)]
                    rows.append(dict(seed=seed,layout=layout,target=target,scales=len(scales),
                                     point=counts[0],extended=counts[1:].sum(),null_pix=null,ratio=ratio,
                                     model=errors[0],unscaled=errors[1],restored=errors[2]))
                    if seed==STARTS[0] and len(scales)>1:
                        np.savez(CACHE/f'beam-{layout}-{target}.npz',truth=truth,model=smooth,restored=restored)
        print(seed,len(rows))
    write(ROOT/'clean.csv',rows)
    for scales in (1,3):
        subset = [r for r in rows if r['scales']==scales]
        print(scales,{k:float(np.mean([r[k] for r in subset])) for k in ('model','unscaled','restored','ratio','extended')})


if __name__=='__main__':
    run()

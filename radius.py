"""Synthetic Einstein-radius recovery in complex visibility space.

Truth uses motion across the integration. Templates assume each measurement
occurs at mid-exposure. Unmodeled station path offsets test robustness.
"""
import numpy as np
from scipy.ndimage import map_coordinates
import instrument as inst
import dynamics as D
from round2 import STARTS, MODELS, OUT, write

RADII = np.array([.523,inst.THETA/inst.ARC,.757])
GRID = np.linspace(.40,.90,51)
PATH_UM = (0,100)


def coords(b):
    # Convert projected baseline meters to fractional (row,column) coordinates.
    n = inst.PIX*inst.PAD
    q = b[...,:2][...,::-1]*(inst.FIELD*inst.PAD/inst.WAVE)+n/2
    if q.min()<1 or q.max()>=n-1:
        raise ValueError('Out-of-bounds Fourier interpolation')
    return q.transpose(-1,*range(q.ndim-1))


def predict(theta, q, width_scale=1.):
    sky = inst.lens(theta*inst.ARC,width_scale)
    spec = inst.fft(np.pad(sky,(inst.PAD-1)*inst.PIX//2))
    return map_coordinates(spec,q,order=1)


def station_phase(seed,um):
    """One independent residual per telescope per integration, common across pairs."""
    g = np.random.default_rng([seed,741])
    path = g.normal(size=(D.STEPS,D.N))*um*1.e-6
    return np.exp(2j*np.pi*(path[:,D.I]-path[:,D.J])/inst.WAVE)


def fit(scores, grid=GRID):
    """Parabolic refinement of the highest profiled likelihood grid point."""
    k = np.argmax(scores,axis=-1)
    i = k.clip(1,len(grid)-2)
    left,mid,right = np.moveaxis(np.take_along_axis(
        scores,i[...,None]+np.arange(-1,2),-1),-1,0)
    curvature = left+right-2*mid
    ok = (k==i)&(curvature<0)
    offset = np.divide(.5*(left-right),curvature,out=np.zeros_like(mid),where=ok)
    return grid[k]+offset*(grid[1]-grid[0]), ~ok


def measurements(h,seeds,width_scale=1.):
    b = D.baselines(h)
    mid = coords((b[:,1:]+b[:,:-1])/2)
    # Simpson quadrature with linear baseline evolution across one integration.
    ends = coords(b)
    phase = np.stack([[station_phase(s,p) for s in seeds] for p in PATH_UM])
    samples = []
    for j,r in enumerate(RADII):
        edge = predict(r,ends,width_scale)
        truth = (edge[:,1:]+4*predict(r,mid,width_scale)+edge[:,:-1])/6
        noise = []
        for seed in seeds:
            g = np.random.default_rng([seed,177,j])
            re,im = g.normal(size=(2,D.STEPS,len(D.I)))
            noise.append(inst.SIGMA*(re+1j*im))
        samples.append(truth*phase+np.stack(noise))
    data = np.stack(samples) # radius, path condition, flight, time, pair
    return mid,data


def infer(h,seeds,grid=GRID,width_scale=1.):
    mid,data = measurements(h,seeds,width_scale)
    scores = []
    for r in grid:
        template = predict(r,mid)
        power = np.einsum('btp,btp->b',template.conj(),template).real
        dot = np.einsum('rnbtp,btp->rnb',data,template.conj()).real
        scores.append(np.maximum(dot,0)**2/power)
    return fit(np.stack(scores,axis=-1),grid)


if __name__=='__main__':
    rows = []
    for model in MODELS:
        h = np.load(OUT/(model+'.npz'))['y']
        est,flag = infer(h,STARTS)
        for j,r in enumerate(RADII):
            for k,um in enumerate(PATH_UM):
                for i,s in enumerate(STARTS):
                    rows.append(dict(model=model,seed=s,radius_as=r,path_um=um,
                                     estimate_as=est[j,k,i],error_mas=1000*(est[j,k,i]-r),
                                     grid_flag=int(flag[j,k,i])))
        print(model,'MAE (mas) for 0,100 um:',np.mean(abs(est-RADII[:,None,None]),axis=(0,2))*1000,
              'grid flags',flag.sum())
    write('radius.csv',rows)

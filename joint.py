"""Exploratory joint profile likelihood for radius and source size."""
import numpy as np
import argparse
from radius import GRID, RADII, PATH_UM, measurements, predict, fit
from round2 import MODELS, OUT, STARTS, write

WIDTHS = np.linspace(.8,1.2,9)
TRUTH = [1.,1.10,1.075]


def peak(z):
    """Quadratic fit in grid units around a discrete maximum, with explicit flags."""
    a = z.reshape(-1,len(WIDTHS),len(GRID))
    row = np.arange(len(a))
    i,j = np.unravel_index(a.reshape(len(a),-1).argmax(1),a.shape[1:])
    w,r = i.clip(1,len(WIDTHS)-2),j.clip(1,len(GRID)-2)
    def f(x,y):
        return a[row,w+x,r+y]
    dw,dr = .5*(f(1,0)-f(-1,0)),.5*(f(0,1)-f(0,-1))
    ww = f(1,0)+f(-1,0)-2*f(0,0)
    rr = f(0,1)+f(0,-1)-2*f(0,0)
    wr = .25*(f(1,1)-f(-1,1)-f(1,-1)+f(-1,-1))
    det = ww*rr-wr**2
    ok = (i==w)&(j==r)&(det>0)&(ww<0)
    x = (wr*dr-rr*dw)/np.where(ok,det,1.)
    y = (wr*dw-ww*dr)/np.where(ok,det,1.)
    ok &= (abs(x)<=1)&(abs(y)<=1)
    width = WIDTHS[i]+np.where(ok,x,0)*(WIDTHS[1]-WIDTHS[0])
    radius = GRID[j]+np.where(ok,y,0)*(GRID[1]-GRID[0])
    return tuple(v.reshape(z.shape[:-2]) for v in (radius,width,~ok))


def profile(z,widths):
    """Follow the likelihood ridge by fitting radius at each trial width."""
    r,edge = fit(z)
    i = z.argmax(-1).clip(1,len(GRID)-2)
    a,b,c = np.moveaxis(np.take_along_axis(z,i[...,None]+np.arange(-1,2),-1),-1,0)
    offset = (r-GRID[i])/(GRID[1]-GRID[0])
    scores = b+.25*(c-a)*offset
    scores = np.where(edge,z.max(-1),scores)
    w,bad = fit(scores,widths)
    j = scores.argmax(-1).clip(1,len(widths)-2)
    ids = j[...,None]+np.arange(-1,2)
    left,mid,right = np.moveaxis(np.take_along_axis(r,ids,-1),-1,0)
    f = (w-widths[j])/(widths[1]-widths[0])
    estimate = mid+.5*f*(right-left)+.5*f*f*(right+left-2*mid)
    return estimate,w,bad|np.take_along_axis(edge,ids,-1).any(-1)


def run(first=False):
    widths = WIDTHS if first else np.linspace(.7,1.35,14)
    rows = []
    for model in MODELS:
        h = np.load(OUT/(model+'.npz'))['y']
        obs = [measurements(h,STARTS,t) for t in TRUTH]
        mid = obs[0][0]
        data = np.stack([a[1] for a in obs])
        z = np.empty((*data.shape[:-2],len(widths),len(GRID)))
        for i,width in enumerate(widths):
            for j,r in enumerate(GRID):
                template = predict(r,mid,width)
                power = np.einsum('btp,btp->b',template.conj(),template).real
                dot = np.einsum('wrnbtp,btp->wrnb',data,template.conj()).real
                z[...,i,j] = np.maximum(dot,0)**2/power
        est,size,bad = peak(z) if first else profile(z,widths)
        fixed,_ = fit(z[...,np.argmin(abs(widths-1.)),:])
        print(model,'flags',bad.sum(),'fixed vs joint MAE in mas by true width')
        for a,width in enumerate(TRUTH):
            print(width,*[np.mean(abs(v[a]-RADII[:,None,None]))*1000 for v in (fixed,est)])
            for (j,k,b),r in np.ndenumerate(est[a]):
                rows.append(dict(model=model,seed=STARTS[b],width=width,radius_as=RADII[j],
                                 path_um=PATH_UM[k],width_fit=size[a,j,k,b],
                                 fixed_mas=1000*(fixed[a,j,k,b]-RADII[j]),
                                 joint_mas=1000*(r-RADII[j]),flag=int(bad[a,j,k,b])))
    write('joint-first.csv' if first else 'joint.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--first',action='store_true')
    run(p.parse_args().first)

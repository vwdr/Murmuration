"""Paired normalized maps at the first fresh release and clearance audit."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from planning_study import ROOT, CACHE, RADII_ARCSEC
from planning_images import HALF_CROP_PIX, I
from compact_study import RELEASES
from spacing_check import IMAGE_LIMIT


def plot():
    fig,axes = plt.subplots(2,3,figsize=(8.7,5.8),layout='constrained',sharex=True,sharey=True)
    limit = (HALF_CROP_PIX+.5)*I.DX/I.ARC
    for j,radius in enumerate(RADII_ARCSEC):
        with np.load(CACHE/f'{radius}-original-deployment.npz') as baseline:
            truth,original = baseline['truth'],baseline['image']
        with np.load(CACHE/f'{radius}-compact-deployment.npz') as compact:
            maps = [truth,original,compact['image']]
        for axis,sky,label in zip(axes[j],maps,('Truth','Original','Compact'),strict=True):
            layer = axis.imshow(sky,origin='lower',extent=(-limit,limit,-limit,limit),
                                vmin=0,vmax=IMAGE_LIMIT,cmap='gray')
            if j==0:
                axis.set_title(label)
            if j==1:
                axis.set_xlabel('Offset (arcsec)')
        axes[j,0].set_ylabel(f'{radius} arcsec ring\nOffset (arcsec)')
    fig.colorbar(layer,ax=axes,label='Normalized intensity (dimensionless)',shrink=.78)
    fig.savefig(ROOT/'Deployment.png',dpi=160)
    with open(ROOT/'encounter.csv') as stream:
        paths = list(csv.DictReader(stream))
    fig,axis = plt.subplots(figsize=(7.2,3.8),layout='constrained')
    for field,label,color in [('blind_m','Blind coast','#944023'),('guard_m','Independent sensing','#194f75')]:
        axis.plot([float(p['end_sec']) for p in paths],[float(p[field]) for p in paths],
                  color=color,label=label,marker='o',markersize=3)
    axis.axhline(100,color='.4',ls='--',label='100 m keep-out')
    axis.set(xlabel='Interval end MET (s)',ylabel='Minimum separation in interval (m)')
    axis.spines[['top','right']].set_visible(False)
    axis.legend(frameon=False)
    fig.savefig(ROOT/'Encounter.png',dpi=160)
    print('Rendered start',RELEASES.start)


if __name__=='__main__':
    plot()

"""Compare measured error with the nominal 90% half-width on one held-out release."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np
import instrument as I
from reliability import CACHE, ROOT, TARGETS
from reliability_maps import Z
from reliability_transfer import TEST

LINEAR_UJY = 8.
TITLES = ('True sky','Ridge estimate','Absolute error','90% half-width')
LABELS = ('Lensed arcs','Binary','Jet phantom')


def draw():
    rows = []
    for target in TARGETS:
        with np.load(CACHE/f'{TEST[0]}-compact-{target}-1.npz') as maps:
            truth,estimate,std = (maps[k]*1e6 for k in ('truth','estimate','std'))
            rows.append([truth,estimate,abs(truth-estimate),Z*std])
    bound = len(truth)*I.DX/I.ARC/2
    norm = AsinhNorm(linear_width=LINEAR_UJY,vmin=0,vmax=np.max(rows))
    plt.style.use('dark_background')
    fig,axes = plt.subplots(3,4,figsize=(12.2,8.6),layout='constrained',sharex=True,sharey=True)
    fig.patch.set_facecolor('#10161c')
    for i,panels in enumerate(axes):
        for j,ax in enumerate(panels):
            field = ax.imshow(rows[i][j],origin='lower',extent=(-bound,bound,-bound,bound),
                              interpolation='nearest',norm=norm,cmap='magma')
            ax.set_xticks([-1,0,1])
            ax.set_yticks([-1,0,1])
            ax.spines[:].set_visible(False)
            if i==0:
                ax.set_title(TITLES[j],fontsize=13,pad=10)
            if j==0:
                ax.set_ylabel(LABELS[i]+'\nNorth (arcsec)',labelpad=8)
            if i==2:
                ax.set_xlabel('East (arcsec)')
    scale = fig.colorbar(field,ax=axes,shrink=.82,pad=.02)
    scale.set_ticks([0,5,10,25,50,100,250,500,1000])
    scale.set_label('Smoothed flux (μJy / pixel)   ·   asinh scale')
    fig.savefig(CACHE/'Murmuration-Uncertainty.png',dpi=175)
    fig.savefig(ROOT/'Uncertainty.png',dpi=100)
    plt.close(fig)


if __name__=='__main__':
    draw()

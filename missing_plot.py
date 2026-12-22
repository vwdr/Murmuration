"""Compare curvature, repeated-measurement scatter and absolute bias on one flight."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np
import instrument as I
from reliability import TARGETS
from missing_entropy import CACHE, ROOT, SEEDS

LINEAR_UJY = 8.
COLUMNS = ('Truth','Entropy fit','Predicted σ','Measured σ','|Mean bias|')
ROWS = ('Arcs','Binary','Jet')
SEED = SEEDS[0]


def draw():
    maps = []
    for target in TARGETS:
        with np.load(CACHE/f'{SEED}-compact-{target}.npz') as fields:
            maps.append([1e6*abs(fields[k]) for k in ('truth','estimate','std','scatter','bias')])
    bound = len(maps[0][0])*I.DX/I.ARC/2
    norm = AsinhNorm(linear_width=LINEAR_UJY,vmin=0,vmax=np.max(maps))
    plt.style.use('dark_background')
    fig,axes = plt.subplots(3,5,figsize=(14,8),layout='constrained',sharex=True,sharey=True)
    fig.patch.set_facecolor('#10161c')
    for i,panels in enumerate(axes):
        for j,ax in enumerate(panels):
            field = ax.imshow(maps[i][j],origin='lower',extent=(-bound,bound,-bound,bound),
                              interpolation='nearest',norm=norm,cmap='magma')
            ax.set_xticks([-1,0,1])
            ax.set_yticks([-1,0,1])
            ax.spines[:].set_visible(False)
            if i==0:
                ax.set_title(COLUMNS[j],fontsize=14,pad=10)
            if j==0:
                ax.set_ylabel(ROWS[i]+'\nNorth (arcsec)',labelpad=8)
            if i==2:
                ax.set_xlabel('East (arcsec)')
    scale = fig.colorbar(field,ax=axes,shrink=.82,pad=.02)
    scale.set_ticks([0,5,10,25,50,100,250,500,1000])
    scale.set_label('Smoothed flux (μJy / pixel)   ·   asinh scale')
    fig.savefig(CACHE/'Murmuration-Bias.png',dpi=155)
    fig.savefig(ROOT/'Bias.png',dpi=100)
    plt.close(fig)


if __name__=='__main__':
    draw()

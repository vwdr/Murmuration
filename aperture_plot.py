"""Matched aperture trajectories and reconstruction losses by release."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from aperture_study import ROOT,CACHE,CUT,D,SPLIT,ORDERS,TARGETS

COLORS = ('#22645e','#b1522e')
DPI = 175


def render():
    fig,(ax,paired) = plt.subplots(1,2,figsize=(10,4.25),layout='constrained')
    met_sec = np.arange(CUT,D.STEPS+1)*D.DT
    for order in ORDERS:
        with np.load(CACHE/f'reward-{order}.npz') as flights:
            uv_m = D.baselines(flights['paths'])[...,:2]
        median_m = np.median(np.linalg.norm(uv_m,axis=-1),axis=-1)
        label = ' → '.join('short' if cue=='0' else 'long' for cue in order)
        ax.plot(met_sec,median_m.mean(0),color=COLORS[int(order[0])],
                ls='-' if order[0]==order[1] else '--',label=label)
    ax.axvline(SPLIT*D.DT,ymax=.84,color='.4',lw=.8)
    ax.set(xlabel='MET (s)',ylabel='Mean of fleet median projected lengths (m)',
           xticks=met_sec[::8],xlim=(met_sec[0],met_sec[-1]))
    ax.legend(frameon=False,fontsize=9,ncol=2,loc='upper left')
    with (ROOT/'choice_test.csv').open() as stream:
        trials = list(csv.DictReader(stream))
    for j,(radius,_) in enumerate(TARGETS):
        short,long = np.array([float(row['error']) for row in trials
                               if int(row['target'])==j]).reshape(2,-1)
        paired.scatter(short,long,color=COLORS[j],s=22,alpha=.8,label=f'{radius:g} arcsec')
    paired.plot([.35,1.42],[.35,1.42],lw=1,color='.35',ls=':',label='Equal error')
    paired.set(xlabel='Short-band image error (unitless)',ylabel='Long-band image error (unitless)',
               aspect='equal',xlim=(.35,1.42),ylim=(.35,1.42))
    paired.legend(frameon=False,fontsize=9,loc='lower right')
    for axis in (ax,paired):
        axis.spines[['top','right']].set_visible(False)
        axis.tick_params(labelsize=8)
    fig.savefig(ROOT/'Transitions.png',dpi=DPI)


if __name__=='__main__':
    render()

"""Evidence from the locked replication and pre-intervention development flight."""
import csv
from pathlib import Path
import runpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from local_study import OUT,fly,D


def effects():
    with (OUT/'confirm_effects.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig,ax = plt.subplots(figsize=(9,4.2),layout='constrained')
    ax.axvline(0,color='#666',lw=1)
    for k,name,c in [(0,'Matched source width','#2c577d'),(1,'35% wider source','#ab5325')]:
        group = rows[4*k:4*k+4]
        m,lo,hi = [[float(row[key]) for row in group] for key in ['mean_delta','low','high']]
        ax.errorbar(m,np.arange(4)[::-1]+(.08 if not k else -.08),xerr=[np.subtract(m,lo),np.subtract(hi,m)],
                    fmt='o' if not k else 's',capsize=3,lw=1.5,color=c,label=name)
    ax.set_yticks(range(4),['0.731″','0.638″','0.547″','All radii'])
    ax.set_ylim(-.45,3.5)
    ax.set_xlim(-.8,.8)
    ax.set_xlabel('Change in absolute radius error (milliarcseconds)')
    ax.set_title('Smaller error',loc='left',fontsize=11)
    ax.set_title('Larger error',loc='right',fontsize=11)
    ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.09))
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    fig.savefig(OUT/'Radius.png',dpi=170)
    plt.close(fig)


def failure():
    original = runpy.run_path(str(Path('journey/2026-12-20/local/109-before.txt')))['fly']
    fig,ax = plt.subplots(figsize=(8,3.6),layout='constrained')
    for fn,c,name in [(original,'#a34121','Scheduled burns only'),(fly,'#22527a','Local emergency override')]:
        h,u,_ = fn('science',[68000])
        y = h[:,0]
        gap = []
        for burn in u[0]:
            for _ in range(18):
                gap.append(np.linalg.norm(D.baselines(y)[0,22]))
                y = D.propagate(y,burn,5.)
        print(name,D.I[22]+1,D.J[22]+1,min(gap),np.argmin(gap)*5)
        ax.plot(np.arange(361)/12,gap[:361],color=c,label=name)
    ax.axhline(100,color='#555',ls='--',lw=1)
    ax.set(xlabel='Elapsed minutes',ylabel='Separation (m)')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(OUT/'Approach.png',dpi=155)


if __name__=='__main__':
    effects()
    failure()

"""Paired differences in image error for the small-source replication."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from risk_credit import ROOT

CONTROLS = ('original','repeated','uniform','short')
LABELS = ('One training draw','Six training draws','Matched switch count','All short')
DPI = 180


def render():
    fig,ax = plt.subplots(figsize=(8.4,3.8),layout='constrained')
    ax.axvline(0,color='.45',lw=1)
    for folder,shift,color,name in ((ROOT,.12,'#25605e','Initial · 96 releases'),
                                    (ROOT/'confirmation',-.12,'#ad4826','Replication · 192 releases')):
        with (folder/'paired.csv').open() as stream:
            contrasts = {row['contrast']:row for row in csv.DictReader(stream)}
        bounds = np.array([[float(contrasts['1 cautious minus '+policy][key])
                            for policy in CONTROLS] for key in ('lo','mean','hi')])
        lo,mean,hi = bounds
        ax.errorbar(mean,np.arange(4)[::-1]+shift,xerr=[mean-lo,hi-mean],fmt='o',
                    color=color,capsize=3,ms=5,label=name)
    ax.set_yticks(np.arange(4)[::-1],LABELS)
    ax.set_ylim(-.55,3.6)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.set_xlabel('Cautious minus comparison image error (unitless)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    fig.savefig(ROOT/'Risk-contrasts.png',dpi=DPI)


if __name__=='__main__':
    render()

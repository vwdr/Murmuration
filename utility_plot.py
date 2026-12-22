"""Paired release intervals and the effect of removing one proposed burn."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from aperture_audit import paired
from utility_report import records
from utility_releases import ROOT, CACHE, HELD

LABELS = ('Random directions','No overlap cost','Local utility','With science floor','Science first')
NAMES = ('random','fuel','full','floor','science')
COLORS = ('#a5b1bf','#a5b1bf','#89c7e4','#89c7e4','#f5bb7a')


def draw():
    scores = records('scores')
    floor = records('floor')
    agents = records('agents')
    plt.style.use('dark_background')
    fig,(left,right) = plt.subplots(1,2,figsize=(13.4,5.3),layout='constrained')
    fig.patch.set_facecolor('#10161d')
    for ax in (left,right):
        ax.set_facecolor('#10161d')
        ax.spines[['top','right']].set_visible(False)
        ax.axhline(0,color='#94a6b4',lw=.9)
        ax.grid(axis='y',color='#33404d',lw=.5)
        ax.set_axisbelow(True)
    for i,(name,color) in enumerate(zip(NAMES,COLORS,strict=True)):
        subset = floor if name=='floor' else [r for r in scores if r['policy']==name]
        field = 'coast_gain' if name=='floor' else 'gain_ujy2'
        gains = np.array([np.mean([float(r[field]) for r in subset if int(r['seed'])==s]) for s in HELD])
        ci = paired(name,gains)
        left.vlines(i,ci['lo'],ci['hi'],color=color,lw=2)
        left.scatter(i,ci['mean'],color=color,s=55)
    left.set_xticks(range(len(NAMES)),LABELS,rotation=20,ha='right')
    left.set_ylabel('MSE reduction vs. coast  [(μJy/pixel)²]')
    left.set_title('Fleet image   /   95% paired intervals',loc='left',pad=14)
    for layout,color in [('original',COLORS[2]),('compact',COLORS[4])]:
        active = [r for r in agents if r['layout']==layout and int(r['action'])!=0]
        right.scatter([float(r['utility_nat']) for r in active],[float(r['gain_ujy2']) for r in active],
                      s=12,alpha=.65,color=color,label=layout.capitalize(),edgecolors='none')
    right.set_yscale('symlog',linthresh=10)
    ticks = [-100,-10,0,10,100,500]
    right.set_yticks(ticks,list(map(str,ticks)))
    right.legend(frameon=False,loc='upper right')
    right.set_xlabel('Local utility gain  [nat]')
    right.set_ylabel('MSE reduction from one proposal  [(μJy/pixel)²]')
    right.set_title('Local utility   /   701 burn proposals',loc='left',pad=14)
    fig.savefig(CACHE/'Murmuration-Tradeoff.png',dpi=165)
    fig.savefig(ROOT/'Tradeoff.png',dpi=110)
    plt.close(fig)


if __name__=='__main__':
    draw()

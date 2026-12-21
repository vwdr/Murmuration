"""Show every matched start and identify the largest negative transfer."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adaptive_swap import FOLDER, TARGETS, SEEDS


def plot():
    with (FOLDER/'trials.csv').open() as f:
        values = {(int(r['seed']),r['mode'],float(r['radius'])):float(r['mae_mas']) for r in csv.DictReader(f)}
    def error(mode):
        return np.array([[values[i,mode,r] for r in TARGETS] for i in SEEDS]).mean(1)
    a = error('correct')
    b = error('static')
    worst = int((a-b).argmax())
    print('Largest adverse case',SEEDS[worst],a[worst],b[worst])
    fig,axes = plt.subplots(1,2,figsize=(10,5),sharey=True,layout='constrained')
    for ax,mode,name in zip(axes,('static','swapped'),('Unchanged weights','Other target')):
        ref = error(mode)
        low,high = 3,14
        low = min(low,np.floor(min(a.min(),ref.min())))
        high = max(high,np.ceil(max(a.max(),ref.max())))
        ax.plot([low,high],[low,high],c='#9e9b95',ls='--',lw=1)
        for win,color in [(True,'#24608c'),(False,'#b4502a')]:
            take = (a<ref)==win
            ax.scatter(ref[take],a[take],s=21,color=color,alpha=.85,lw=0)
        ax.set_title(f'{sum(a<ref)} of 128 improved',loc='left',fontsize=12)
        ax.set(xlim=(low,high),ylim=(low,high),xlabel=name+'  (mas)',aspect='equal')
        ax.spines[['top','right']].set_visible(False)
        if mode=='static':
            ax.annotate(str(SEEDS[worst]),xy=(ref[worst],a[worst]),xytext=(-32,18),
                        textcoords='offset points',arrowprops=dict(arrowstyle='-',color='#888'),fontsize=9)
    axes[0].set_ylabel('Correct target  (mas)')
    fig.savefig(FOLDER/'Swap.png',dpi=160)


if __name__=='__main__':
    plot()

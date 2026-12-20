"""Aggregate by matched start before resampling. All checkpoints stay fixed."""
import numpy as np
from round2 import OUT,STARTS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = ['drift','rotate','scratch','survey']
LABELS = ['Free drift','Rotation','Cold RL','Imitation + RL']


def read(name):
    return np.genfromtxt(OUT/(name+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')


def by_start(table,key,absolute=False):
    groups = []
    for model in NAMES:
        vals = table[np.char.startswith(table['model'],model)]
        groups.append([np.mean(np.abs(a) if absolute else a)
                       for s in STARTS for a in [vals[vals['seed']==s][key]]])
    return np.array(groups)


def report():
    flight = read('flight')
    s = read('sensitivity')
    wide = read('stress')
    assert len(s)==len(wide)==1536 and len(flight)==256
    for k in ['model','seed','radius_as','path_um']:
        np.testing.assert_array_equal(s[k],wide[k])
    s['wide_error_mas'] = wide['wide_error_mas']
    s['flagged'] += wide['flagged']
    print('Median and maximum absolute grid shift (mas)',np.median(abs(s['grid_shift_mas'])),
          np.max(abs(s['grid_shift_mas'])))
    print('Boundary or curvature flags',s['flagged'].sum())
    rng = np.random.default_rng(71)
    idx = rng.integers(0,len(STARTS),(10000,len(STARTS)))
    arrays = [by_start(flight,k) for k in ('cosine','fuel_g')]
    arrays.extend(by_start(s[s['path_um']==um],key,True)
                  for key in ('fine_error_mas','wide_error_mas') for um in (0,100))
    for name,a in zip(('cosine','fuel','fine','fine100','wide','wide100'),arrays):
        print(name, 'mean in order',NAMES,a.mean(1).round(5))
        for i in [2,1]:
            d = a[3]-a[i]
            print('survey minus',NAMES[i],round(d.mean(),5),
                  'paired interval',np.quantile(d[idx].mean(1),[.025,.975]).round(5))
    fig,axs = plt.subplots(1,3,figsize=(14,5.9),facecolor='#f6f6f1')
    fig.subplots_adjust(left=.12,right=.98,top=.74,bottom=.23,wspace=.3)
    fig.text(.038,.89,'How well does each fleet measure the ring?',fontsize=22,weight='bold',color='#152d43')
    fig.text(.038,.815,'32 shared starts   /   3 ring radii   /   3 training seeds for each learned controller',fontsize=12,color='#39546a')
    for i,(ax,arr,title,unit) in enumerate(zip(axs,[arrays[1],arrays[2],arrays[3]],
            ['Propellant','Ideal calibration','100 µm path error'],
            ['Fleet total (g)','Mean absolute error (mas)','Mean absolute error (mas)'])):
        ax.set_facecolor('#f6f6f1')
        ax.spines[:].set_visible(False)
        ax.set_title(title,loc='left',fontsize=14,weight='bold',color='#152d43',pad=14)
        ax.set_xlabel(unit,labelpad=10)
        ax.set_xlim(-1.3 if i==0 else 0,26 if i==0 else 1.65)
        ax.set_ylim(-.5,3.5)
        ax.set_yticks(range(4),LABELS[::-1] if i==0 else ['']*4)
        ax.tick_params(length=0,pad=6,labelsize=11,colors='#39546a')
        ax.grid(axis='x',color='#dfdfd9',zorder=0)
        for j,v in enumerate(arr):
            col = ['#7794a7','#42586e','#c86535','#008575'][j]
            ax.scatter(v,3-j+rng.uniform(-.14,.14,len(v)),s=18,alpha=.39,color=col,clip_on=False)
            ax.scatter(v.mean(),3-j,marker='D',s=70,color=col,ec='white',zorder=4,clip_on=False)
            ax.text(v.mean(),3-j+.235,f'{v.mean():.2f}',ha='center',color=col,weight='bold')
    fig.text(.038,.065,'Each dot is one starting formation averaged over applicable seeds and radii. Diamonds show overall means. Lower is better.   •   mas = milliarcseconds',fontsize=10,color='#39546a')
    fig.savefig(OUT/'measurement.png',dpi=108)


if __name__=='__main__':
    report()

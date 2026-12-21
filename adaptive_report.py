"""Summarize paired trials with starts as the unit of inference."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adaptive_study import OUT, write
from local_stats import paired


def report():
    folder = OUT/'held'
    with (folder/'fits.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len(data)==128*20
    effects = []
    for w in [1.35,1.]:
        for part in ['held','all']:
            for mask in ['own','common']:
                rows = [r for r in data if r['period']==part and r['mask']==mask and float(r['width'])==w]
                for key in ['joint_mas','fixed_mas']:
                    for base in (['static','flock'] if mask=='own' else ['static']):
                        e = paired(rows,key,'adapt',base)
                        assert e['n']==128
                        effects.append(dict(width=w,period=part,mask=mask,**e))
                        if base=='static':
                            print(w,part,mask,key,*[round(e[x],4) for x in
                                  ['mean_new','mean_base','mean_delta','low','high','lower_count']])
                if mask=='own':
                    for mode in ['flock','static','adapt']:
                        z = [r for r in rows if r['mode']==mode]
                        print(mode,'flagged',sum(int(r['flag']) for r in z),
                              'mean fitted width',np.mean([float(r['width_fit']) for r in z]),
                              'min m',min(float(r['min_m']) for r in z))
                    within = [dict(r,mode=m,error=float(r[k])) for r in rows if r['mode']=='adapt'
                              for m,k in [('joint','joint_mas'),('fixed','fixed_mas')]]
                    effects.append(dict(width=w,period=part,mask=mask,**paired(within,'error','joint','fixed')))
    write(folder/'effects.csv',effects)
    print('fleet fuel range',min(float(r['fuel_g']) for r in data),max(float(r['fuel_g']) for r in data))
    fig,ax = plt.subplots(figsize=(8,4.3),layout='constrained')
    select = [e for e in effects if e['base']=='static' and e['mask']=='own' and e['field']=='joint_mas']
    for j,e in enumerate(select):
        y = 3-j
        x = e['mean_delta']
        ax.errorbar(x,y,xerr=[[x-e['low']],[e['high']-x]],fmt='o',lw=1.8,capsize=4,
                    color='#255c86' if j<2 else '#957338')
    ax.axvline(0,color='#555',lw=.9)
    ax.set_yticks([3,2,1,0],['35% wider  /  last 72 min','35% wider  /  full flight',
                            'Nominal  /  last 72 min','Nominal  /  full flight'])
    ax.set_ylim(-.5,3.5)
    ax.set_title('Adaptive better',loc='left',fontsize=11)
    ax.set_title('Static better',loc='right',fontsize=11)
    ax.set_xlabel('Adaptive minus static absolute radius error (mas)')
    ax.tick_params(axis='y',length=0)
    ax.spines[['left','top','right']].set_visible(False)
    fig.savefig(folder/'Effects.png',dpi=170)


if __name__=='__main__':
    report()

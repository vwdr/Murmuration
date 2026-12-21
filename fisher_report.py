"""Resample starts with all targeting, intervention and training choices fixed."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fisher_study import ROOT, MODES, STRESS, STARTS, SKIES, write


def report():
    with open(ROOT/'trials.csv') as f:
        rows = list(csv.DictReader(f))
    assert [(float(r['target']),int(r['angle']),r['case'],r['mode'],int(r['seed'])) for r in rows]==[
        (s,a,c,m,i) for s in SKIES for a in (0,90) for c in STRESS for m in MODES for i in STARTS]
    def read(k):
        return np.array([float(r[k]) for r in rows]).reshape(4,4,len(MODES),len(STARTS))
    mae = read('mae_mas').mean(0)
    rng = np.random.default_rng(860)
    idx = rng.integers(len(STARTS), size=(20000, len(STARTS)))
    print('Min separation, fuel range, min pairs and overrides', read('gap_m').min(),
          read('fuel_g').min(), read('fuel_g').max(), read('pairs').min(), read('overrides').sum())
    stats = []
    for c, case in enumerate(STRESS):
        print(case, 'MAE', mae[c].mean(-1).round(4), 'flags', read('flags')[:,c].sum((0,2)))
        for j, mode in enumerate(MODES):
            delta = mae[c,j]-mae[c,0]
            lo, hi = np.quantile(delta[idx].mean(1), [.025,.975])
            stats.append(dict(case=case, mode=mode, mae=mae[c,j].mean(), delta=delta.mean(),
                              low=lo, high=hi, wins=int((delta<0).sum()),
                              flags=int(read('flags')[:,c,j].sum()),
                              local_sd=read('end_sd')[:,c,j].mean(),
                              forecast_mae=read('forecast_mae')[:,c,j].mean()))
            if j==3:
                print(stats[-1], 'worst', STARTS[delta.argmax()], delta.max())
        for a,b in [(3,2),(3,1),(5,4)]:
            z = mae[c,a]-mae[c,b]
            print(MODES[a], 'minus', MODES[b], z.mean(), np.quantile(z[idx].mean(1), [.025,.975]))
    write(ROOT/'summary.csv',stats)
    with open(ROOT/'alternatives.csv') as f:
        alternatives = list(csv.DictReader(f))
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    labels = ['Nominal','25% packet loss','10× nav noise','Both']
    for c,case in enumerate(STRESS):
        y = 3-c
        p = 100*np.mean([float(r['best_fraction']) for r in alternatives if r['case']==case])
        axes[0].barh(y,p,height=.42,color='#275977')
        axes[0].text(p-2,y,f'{p:.1f}%',va='center',ha='right',color='white')
        row = stats[c*len(MODES)+3]
        axes[1].plot([row['low'],row['high']],[y,y],lw=2,color='#275977')
        axes[1].scatter(row['delta'],y,s=45,color='#275977')
    axes[0].set(xlim=(0,100), xlabel='Best local burn identified (%)',yticks=range(4),yticklabels=labels[::-1])
    axes[1].axvline(0,color='.6',lw=.8,zorder=-1)
    axes[1].set(xlabel='Change in fleet radius error (mas)',yticks=[])
    for ax in axes:
        ax.spines[['left','right','top']].set_visible(False)
        ax.set_ylim(-.6,3.6)
        ax.tick_params(axis='y',length=0)
    fig.savefig(ROOT/'Results.png',dpi=160)


if __name__=='__main__':
    report()

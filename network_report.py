"""All inference is paired by release after averaging skies and learner seeds."""
import csv
import numpy as np
from network_study import STARTS,SKIES,POLICIES,ROOT,write


def report():
    with open(ROOT/'trials.csv') as f:
        rows = list(csv.DictReader(f))
    assert [(float(r['radius']),int(r['angle']),r['case'],r['mode'],int(r['seed']),int(r['start']))
            for r in rows]==[(s,a,c,m,j,i) for s in SKIES for a in (0,90) for c in ('clean','burst')
                             for m,j in POLICIES for i in STARTS]
    def read(key):
        return np.array([float(r[key]) for r in rows]).reshape(4,2,len(POLICIES),len(STARTS))
    print('Min gap, min pairs, overrides',read('gap_m').min(),read('pairs').min(),read('overrides').sum())
    print('RMS arcsec, mean voltage',read('rms_arcsec').mean(),read('voltage').mean())
    draws = np.random.default_rng(893).integers(len(STARTS),size=(20000,len(STARTS)))
    table, contrasts = [],[]
    for c,case in enumerate(('clean','burst')):
        values = {}
        for mode in dict(POLICIES):
            ids = [j for j,(label,_) in enumerate(POLICIES) if label==mode]
            def select(key):
                return read(key)[:,c][:,ids]
            values[mode] = select('mae_mas').mean((0,1))
            stats = dict(case=case,mode=mode,mae=values[mode].mean(),flags=select('flags').sum(),
                         grams=select('fuel_g').mean(),coasts=select('isolated').mean(),
                         shared=select('shared').mean(),forecast=select('forecast_mae').mean(),
                         brier=select('brier_sum').sum()/select('opportunities').sum(),
                         persist=select('persist_sum').sum()/select('opportunities').sum())
            table.append(stats)
            print(case,mode,*[round(float(x),5) for x in list(stats.values())[2:]])
        for a,b in [('collective','link'),('link','fisher'),('robust','nominal'),('robust','bc')]:
            delta = values[a]-values[b]
            low,high = np.quantile(delta[draws].mean(1),[.025,.975])
            contrasts.append(dict(case=case,mode=a,reference=b,delta=delta.mean(),low=low,high=high,
                                  wins=sum(delta<0),worst=STARTS[delta.argmax()],peak=delta.max()))
            print(case,a,b,delta.mean(),low,high,sum(delta<0),STARTS[delta.argmax()],delta.max())
    write(ROOT/'summary.csv',table)
    write(ROOT/'contrasts.csv',contrasts)


if __name__=='__main__':
    report()

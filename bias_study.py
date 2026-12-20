"""Held-out bias estimation test, paired by disturbance and release."""
import csv
import numpy as np
from feedback import OUT, simulate, NAMES
from feedback_study import summarize


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    errors = np.random.default_rng(65000).normal(size=(64,3))*.0001
    biases = np.random.default_rng(65002).normal(size=(64,2))*.0003
    rows = []
    for reverse in (False,True):
        for aug in (False,True):
            result = simulate(errors,65001,bias=biases,augment=aug,reverse=reverse)
            m = summarize(*result)
            for i in (3,4):
                stats = result[-1][i-3]
                print('reverse',reverse,'augmented',aug,NAMES[i],'mean NIS NEES coverage',
                      stats.mean(0)[[0,1,5]],'median RMS, delta-v',
                      np.median(m['rms_m'][i]),np.median(m['dv_mm_s'][i]))
                for j,(nis,nees,r2,v2,b,c) in enumerate(stats):
                    rows.append(dict(trial=j,reverse=reverse,augmented=aug,policy=NAMES[i],
                                     bx=biases[j,0],by=biases[j,1],nis=nis,nees=nees,
                                     coverage=c,pos_rms_m=np.sqrt(r2),path_bias_m=b,
                                     **{k:v[i,j] for k,v in m.items()}))
    with (OUT/'bias.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run()

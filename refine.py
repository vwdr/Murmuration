"""Re-integrate fixed command sequences to check near misses at finer resolution."""
import csv
import numpy as np
from evaluate import simulate
import dynamics as D

rows = list(csv.DictReader(open('evidence/validation.csv')))
for model in sorted(set(r['model'] for r in rows)):
    candidates = sorted((r for r in rows if r['model']==model),key=lambda r:float(r['min_m']))
    for i,row in enumerate(candidates):
        if i and not int(row['violation']):
            continue
        seed = int(row['seed'])
        h,u,_ = simulate(model,[seed])
        y = h[:,0]
        gap = np.inf
        for control in u[0]:
            for step in range(18):
                z = D.propagate(y,control[None],dt=5.)
                gap = min(gap,D.closest(y,z)[0])
                y = z
        print(model,seed,'90 s',round(float(row['min_m']),4),'5 s',round(gap,4))
        assert (gap<D.KEEP)==bool(int(row['violation']))

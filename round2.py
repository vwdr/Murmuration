"""Run the held-out comparison, with substep audits of closest pairs."""
import csv
from pathlib import Path
import numpy as np
import dynamics as D
import instrument as inst
from evaluate import metrics,simulate

STARTS = range(40000,40032)
MODELS = ['drift','rotate']+[p+str(i) for p in ('scratch','survey') for i in (11,22,33)]
OUT = Path('runs/round2')


def write(name, rows):
    with (OUT/name).open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def audit(h,u):
    # Reintegrate all vehicles under the same commands at 5 s resolution.
    y = h[:,0]
    mins = np.full(len(y),np.inf)
    for action in u.swapaxes(0,1):
        for _ in range(18):
            z = D.propagate(y,action,dt=5.)
            mins = np.minimum(mins,D.closest(y,z))
            y = z
    return mins


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    rows = []
    for name in MODELS:
        h,u,r = simulate(name,STARTS)
        min5 = audit(h,u)
        span = np.abs(D.baselines(h)[...,:2]).max()
        print(name,'max component (m)',round(span,2),'minimum 5s gap (m)',round(min5.min(),2))
        np.savez_compressed(OUT/(name+'.npz'),y=h,u=u)
        group = []
        for idx,seed in enumerate(STARTS):
            m = metrics(h[idx],u[idx],seed)
            group.append(dict(model=name,seed=seed,min_5s_m=min5[idx],
                              breach_5s=int(min5[idx]<D.KEEP),**m))
        rows.extend(group)
        print({k:round(float(np.mean([a[k] for a in group])),5)
               for k in ('cosine','fuel_g','breach_5s','cells')})
    write('flight.csv',rows)
    for i in (11,22,33):
        a,b = [[r['cosine'] for r in rows if r['model']==p+str(i)] for p in ('survey','scratch')]
        diff = np.subtract(a,b)
        print(i,'paired mean cosine gain',diff.mean(),'wins',sum(diff>0),'of',len(diff))


if __name__=='__main__':
    run()

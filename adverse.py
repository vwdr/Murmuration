"""Reproduce both archived radii and check sensitivity to another noise stream."""
import numpy as np
import csv
from pathlib import Path
from adaptive_swap import TARGETS, draw, EXTENDED
from adaptive_study import D, CUT, GRID, predict, coords, observing, profile, write
from adaptive import measurements, branch, fly, BANK

OUT = Path('runs/learning')


def diagnostics(h,u,r):
    b = D.baselines(h[0,CUT:])
    q = coords((b[1:]+b[:-1])/2)
    edge = predict(r,coords(b),1.35)
    sky = .15*(edge[1:]+edge[:-1]+4*predict(r,q,1.35))/6
    mask = observing(u)[0,CUT:]
    data = []
    for seed in [74087,*range(89000,89016)]:
        phase,noise = draw(0,seed)
        data.append((phase*sky+noise)[:,mask])
    data = np.concatenate(data)
    z = np.empty((len(data),len(EXTENDED),len(GRID)))
    for j,width in enumerate(EXTENDED):
        templates = np.stack([predict(radius,q,width)[mask] for radius in GRID])
        dot = (data@templates.conj().T).real
        z[:,j] = dot.clip(0)**2/(abs(templates)**2).sum(1)
    radius,width,bad = profile(z,EXTENDED)
    return 1000*(radius-r),width,bad


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    with open('evidence/adaptive/swap.csv') as f:
        archive = {(float(row['radius']),row['mode']):float(row['mae_mas'])
                   for row in csv.DictReader(f) if row['seed']=='74087'}
    seeds = [74087]
    h,u,_ = fly('fixed_ensemble',seeds)
    rows = []
    for r in TARGETS:
        y,c,w,_ = branch(h,u,seeds,measurements(h,seeds,r,1.35))
        print('station radii',r,w[0]@np.array(BANK)[:,0])
        for label,a,b in [('static',h,u),('correct',y,c)]:
            err,width,bad = diagnostics(a,b,r)
            mae = abs(err[:16]).mean()
            print(r,label,mae,'max',abs(err[:16]).max(),'median',np.median(abs(err[:16])),
                  'new MAE',abs(err[16:]).mean(),'flags',sum(bad[16:]))
            np.testing.assert_allclose(mae,archive[r,label],atol=1e-6)
            for i,e in enumerate(err):
                rows.append(dict(radius=r,policy=label,draw=i,error_mas=e,width=width[i],flag=int(bad[i])))
    write(OUT/'adverse.csv',rows)


if __name__=='__main__':
    run()

"""Cross-check the two-target vectorized scores against separate scalar fits."""
import csv
import numpy as np
from adaptive_swap import FOLDER, TARGETS, SEEDS, START, REPS
from adaptive_repeat import EXTENDED, draw
from adaptive_study import RADIUS, CUT, D, coords, predict, profile, observing
from local_flock import BUDGET
from radius import GRID


def validate():
    with (FOLDER/'trials.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(SEEDS)*len(TARGETS)*3
    assert len({(r['mode'],r['seed'],r['radius']) for r in rows})==len(rows)
    assert all(abs(float(r['fuel_g'])-8000*BUDGET)<1e-7 for r in rows)
    for mode in ('correct','static','swapped'):
        sub = [r for r in rows if r['mode']==mode]
        print(mode,'flags',sum(int(r['flags']) for r in sub),'of',len(sub)*REPS,
              'min range',min(float(r['min_m']) for r in sub),
              'missed pair integrations',sum(1008-int(r['pairs']) for r in sub))
    # Check the first release guided by the large target. Build transmissions
    # for both possible evaluation targets and select active rows explicitly.
    with np.load(FOLDER/f'{RADIUS}.npz') as f:
        h = f['h'][0,CUT:]
        mask = observing(f['u'][:1])[0,CUT:]
    b = D.baselines(h)
    q = coords(.5*(b[1:]+b[:-1]))
    phase,noise = draw(0,START)
    data = []
    for r in TARGETS:
        edges = predict(r,coords(b),1.35)
        vis = .15*(edges[1:]+4*predict(r,q,1.35)+edges[:-1])/6
        data.append((phase*vis+noise)[:,mask])
    scores = np.empty((2,REPS,len(EXTENDED),len(GRID)))
    for i,width in enumerate(EXTENDED):
        for j,r in enumerate(GRID):
            v = predict(r,q,width)[mask]
            dot = (np.stack(data)*v.conj()).real.sum(-1)
            scores[:,:,i,j] = dot.clip(0)**2/np.vdot(v,v).real
    for (r,arr) in zip(TARGETS,profile(scores,EXTENDED)[0]):
        row = next(x for x in rows if int(x['seed'])==START and float(x['radius'])==r
                   and x['steer']==str(RADIUS))
        diff = abs(float(row['mae_mas'])-1000*abs(arr-r).mean())
        print('MAE discrepancy in mas',r,diff)
        assert diff<1e-7


if __name__=='__main__':
    validate()

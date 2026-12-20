"""Check if the original coast horizon truncated an approach."""
import csv
import numpy as np
from evaluate import simulate
from guidance import loss_audit
from guidance_study import SEEDS,OUT
import dynamics as D


def compare():
    rows = []
    for typ in ['scratch','guard-scratch','survey','guard-survey']:
        group = []
        for seed in (11,22,33):
            policy = typ+str(seed)
            h = simulate(policy,SEEDS)[0]
            common,solo = loss_audit(h,dt=15,horizon=3600)
            for i,start in enumerate(SEEDS):
                group.append(dict(policy=policy,start=start,common_60m=common[i].min(),
                                  single_60m=solo[i].min()))
        print(typ,'60 min failures (common, single)',*[sum(r[k]<100 for r in group)
              for k in ['common_60m','single_60m']])
        rows.extend(group)
    with (OUT/'extension.csv').open('w') as out:
        w = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def trajectories(policy,dt=5):
    h = simulate(policy,[60015])[0][0]
    y = h[67]
    path = [y]
    for _ in range(3600//dt):
        y = D.propagate(y,np.zeros((8,3)),dt=dt)
        path.append(y)
    return np.stack(path)


if __name__=='__main__':
    for name in ['survey22','guard-survey22']:
        h = trajectories(name)
        r = np.linalg.norm(h[:,3,:3]-h[:,4,:3],axis=1)
        print(name,'M04-05 T+0,30,60 min',r[::360],'minimum, time (s)',r.min(),r.argmin()*5)
    compare()

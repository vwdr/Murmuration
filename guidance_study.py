"""Frozen matched cohort. Nominal and fault paths are scored separately."""
import csv
from pathlib import Path
import numpy as np
from evaluate import simulate,metrics
from guidance import loss_audit
from round2 import audit

OUT = Path('runs/guidance')
SEEDS = range(60000,60016)


def collect(model,seeds):
    log = []
    h,u,_ = simulate(model,seeds,log)
    stats = np.stack(log) if log else np.zeros((80,len(seeds),2))
    common,solo = loss_audit(h,dt=15)
    normal = audit(h,u)
    rows = []
    for i,seed in enumerate(seeds):
        m = metrics(h[i],u[i],seed)
        rows.append(dict(policy=model,start=seed,nominal_m=normal[i],
                         common_m=common[i].min(),common_step=1+common[i].argmin(),
                         single_m=solo[i].min(),single_step=1+solo[i].argmin()//8,
                         failed_vehicle=1+solo[i].argmin()%8,changed=int(stats[:,i,0].sum()),
                         max_slack_m=stats[:,i,1].max(),fuel_g=m['fuel_g'],cosine=m['cosine']))
    return rows


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    rows = []
    for typ in ['scratch','survey']:
        for variant in ['','guard-']:
            subset = []
            for seed in [11,22,33]:
                subset += collect(variant+typ+str(seed),SEEDS)
            rows.extend(subset)
            print(variant+typ,'counts <100m and minimum by mode')
            for k in ('nominal_m','common_m','single_m'):
                print(k,sum(r[k]<100 for r in subset),min(r[k] for r in subset))
            print('average fuel, cosine',*(np.mean([r[k] for r in subset]) for k in ('fuel_g','cosine')),
                  'interventions',sum(r['changed'] for r in subset),
                  'max slack',max(r['max_slack_m'] for r in subset))
    with (OUT/'coast.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

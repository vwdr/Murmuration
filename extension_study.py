import csv
import numpy as np
from guidance import loss_audit
from guidance_study import OUT
from evaluate import simulate, metrics
from round2 import audit
from horizon import trajectories


def run():
    starts = range(61000,61016)
    rows = []
    for typ in ('survey','guard-survey','long-survey'):
        group = []
        for seed in (11,22,33):
            name = typ+str(seed)
            log = []
            h,u,_ = simulate(name,starts,log)
            normal = audit(h,u)
            flags = np.stack(log) if log else np.zeros((80,len(starts),2))
            common,solo = loss_audit(h,15,1800)
            c,s = loss_audit(h,15,3600)
            for i,start in enumerate(starts):
                score = metrics(h[i],u[i],start)
                group.append(dict(name=name,seed=start,nominal=normal[i],common30=common[i].min(),
                                  single30=solo[i].min(),common60=c[i].min(),single60=s[i].min(),
                                  slack=flags[:,i,1].max(),first_slack=flags[0,i,1],
                                  interventions=int(flags[:,i,0].sum()),fuel_g=score['fuel_g'],
                                  saturation=score['saturation'],cosine=score['cosine']))
        rows.extend(group)
        print(typ,'failures nominal, common30, single30, common60, single60',
              *[sum(r[k]<100 for r in group) for k in ('nominal','common30','single30','common60','single60')])
        print('means',*[round(np.mean([r[k] for r in group]),5) for k in ('fuel_g','saturation','cosine')],
              'slack cases',sum(r['slack']>.001 for r in group))
    with (OUT/'fresh.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    h = trajectories('long-survey22')
    r = np.linalg.norm(h[:,3,:3]-h[:,4,:3],axis=1)
    print('60 min planner, 60015, M04/05 minimum',r.min(),'at',r.argmin()*5)
    run()

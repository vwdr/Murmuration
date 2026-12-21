"""Paired percentile intervals. Average over targets and noise within release."""
import csv
import numpy as np
from local_study import OUT,TRUTH


def load(label):
    with (OUT/(label+'.csv')).open() as f:
        return list(csv.DictReader(f))


def paired(rows,key,new,base,r=None):
    def read(mode):
        groups = {}
        for row in rows:
            if row['mode']==mode and (r is None or float(row['radius'])==r):
                groups.setdefault(row['seed'],[]).append(float(row[key]))
        return {s:np.mean(x) for s,x in groups.items()}
    a,b = read(new),read(base)
    assert a.keys()==b.keys() and a
    d = np.array([a[k]-b[k] for k in a])
    boot = np.random.default_rng(79000).choice(d,(10000,len(d))).mean(1)
    return dict(mode=new,base=base,field=key,radius=r,n=len(d),lower_count=sum(d<0),
                mean_new=np.mean(list(a.values())),mean_base=np.mean(list(b.values())),
                mean_delta=d.mean(),low=np.quantile(boot,.025),high=np.quantile(boot,.975))


def summarize():
    results = []
    for label in ['paired','prior','stress','repeat']:
        rows = load(label)
        for new,base in [('science','flock'),('ensemble','flock'),('fixed_science','fixed_flock'),
                         ('fixed_ensemble','fixed_flock')]:
            if not any(x['mode']==new for x in rows):
                continue
            if label=='repeat':
                series = [paired(rows,'mae_mas',new,base,r) for r in [None,*TRUTH]]
            else:
                series = [paired(rows,key,new,base) for key in
                          ['matched_mas','wide_mas','fuel_g','cells','end_alignment','end_radius_m','pairs']]
            for row in series:
                results.append(dict(label=label,**row))
                if row['field'] in ('matched_mas','mae_mas'):
                    print(label,new,row['radius'],*(round(float(row[k]),4) for k in
                          ['mean_new','mean_base','mean_delta','low','high','lower_count']))
    with (OUT/'effects.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
        w.writeheader()
        w.writerows(results)


if __name__=='__main__':
    summarize()

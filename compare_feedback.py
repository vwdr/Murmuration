"""Paired percentile intervals with entire release as the resampling unit."""
import csv
import numpy as np
from feedback import OUT


def summary():
    with (OUT/'trials.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['case']=='nominal']
    def read(name,key):
        return np.array([float(r[key]) for r in rows if r['controller']==name])
    idx = np.random.default_rng(67000).integers(128,size=(10000,128))
    for key in ['rms_m','dv_mm_s','impulses','with_burns_lost','geometry_lost']:
        d = read('trigger',key)-read('filter',key)
        print(key,'paired mean difference',d.mean(),'95% interval',
              np.quantile(d[idx].mean(1),[.025,.975]))
    for name in ('coast','trim','truth','filter','trigger'):
        print(name,'min separation',min(read(name,'min_range_m')),
              'total geometric misses',sum(read(name,'geometry_lost')),
              'total saturated',sum(read(name,'saturated')))


if __name__=='__main__':
    summary()

"""Keep both deployments and three targets paired within a release."""
import csv
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from aperture_audit import paired
from imaging_audit import write
from utility_releases import HELD, ROOT
from utility_game import REGRET_TOL_NAT


def records(name):
    with (ROOT/f'{name}.csv').open() as stream:
        return list(csv.DictReader(stream))


def report():
    scores,games,agents = map(records,('scores','games','agents'))
    intervals = []
    for layout in ('original','compact','pooled'):
        means = {}
        for policy in ('coast','science','fuel','random','full','serial'):
            subset = [r for r in scores if r['policy']==policy and layout in ('pooled',r['layout'])]
            means[policy] = {}
            for k in ('burns','fuel_g','gain_ujy2','mse_ujy2'):
                means[policy][k] = np.array([np.mean([float(r[k]) for r in subset if int(r['seed'])==s])
                                              for s in HELD])
            print(layout,policy,*[round(float(a.mean()),5) for a in means[policy].values()],
                  'lost',sum(float(r['gain_ujy2'])<0 for r in subset),'overrides',sum(int(r['overrides']) for r in subset))
        for k in ('gain_ujy2','fuel_g'):
            for policy,baseline in [('full','coast'),('full','science'),('full','random'),
                                    ('full','fuel'),('fuel','science'),('serial','full')]:
                intervals.append(dict(layout=layout,metric=k,**paired(policy+'-'+baseline,
                                      means[policy][k]-means[baseline][k])))
    write(ROOT/'intervals.csv',intervals)
    for label in ('full','serial'):
        subset = [r for r in games if r['policy']==label]
        print(label,Counter(r['status'] for r in subset),Counter(r['steps'] for r in subset))
        for k in ('spread_nat','defect_nat','regret_nat'):
            values = np.array([float(r[k]) for r in subset])
            print(k,np.median(values),values.max(),'nonzero',sum(values>REGRET_TOL_NAT))
    active = [r for r in agents if int(r['action'])!=0]
    print('gap m',min(float(r['gap_m']) for r in scores))
    print('positive local, negative fleet',sum(float(r['utility_nat'])>0 and float(r['gain_ujy2'])<0
          for r in active),'of',len(active),'positive local',sum(float(r['utility_nat'])>0 for r in active))
    print('rank',spearmanr([float(r['utility_nat']) for r in active],
                           [float(r['gain_ujy2']) for r in active]).statistic)


if __name__=='__main__':
    report()

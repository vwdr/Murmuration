"""Locked independent replication of the exploratory noise-repeat result."""
import csv
import numpy as np
import local_study as study
import local_repeat as repeat
from local_stats import load, paired


def run():
    modes = ['fixed_flock','fixed_ensemble']
    starts = range(71000,71128)
    study.run(modes,starts,'confirm')
    data = load('confirm')
    assert max(abs(float(row['fuel_g'])-study.BUDGET*8000) for row in data)<1e-7
    print('missed samples',sum(1680-int(row['pairs']) for row in data))
    effects = []
    for width,label in [(1.,'confirm_matched'),(1.35,'confirm_wide')]:
        repeat.run('confirm',starts,modes,width,label)
        rows = load(label)
        print(label,'fit flags',sum(int(r['flags']) for r in rows))
        for r in [None,*study.TRUTH]:
            e = paired(rows,'mae_mas',modes[1],modes[0],r)
            effects.append(dict(label=label,**e))
            print(r,*[round(float(e[k]),5) for k in
                      ('mean_new','mean_base','mean_delta','low','high','lower_count')])
    with (study.OUT/'confirm_effects.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=effects[0],lineterminator='\n')
        w.writeheader()
        w.writerows(effects)


if __name__=='__main__':
    run()

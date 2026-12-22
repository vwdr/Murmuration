"""Replay the frozen time-block selector under paired changes to calibration."""
import numpy as np
import instrument as I
from aperture_audit import paired
from imaging_audit import write
from imaging_solver import operator
from inverse_flights import LAYOUTS, track
from inverse_bench import fit
from inverse_select import fold_ids, validation, NAMES
from planning_images import restored
from reliability import conditions, ROOT, STARTS


def run():
    rows = []
    for seed in STARTS:
        for layout in LAYOUTS:
            folds = fold_ids(track(seed,layout)[1])
            for target,drift,uv,vis,phot,sky,_ in conditions(seed,layout):
                choice = validation(uv,vis,phot,folds).argmin()
                matrix = operator(uv)
                truth = restored(sky)
                errors = np.array([np.linalg.norm(restored(fit(matrix,vis,I.SIGMA,phot,r))-truth)
                                   for r in (1.,None)])
                rows.append(dict(seed=seed,layout=layout,target=target,drift=int(drift),choice=NAMES[choice],
                                 selected=errors[choice],ridge=errors[0],entropy=errors[1],oracle=errors.min()))
    write(ROOT/'selection.csv',rows)
    contrasts = []
    for drift in (0,1):
        subset = [r for r in rows if r['drift']==drift]
        means = {k:np.array([np.mean([r[k] for r in subset if r['seed']==s]) for s in STARTS])
                 for k in ('selected','ridge','entropy','oracle')}
        print(drift,{k:float(v.mean()) for k,v in means.items()})
        for k in ('ridge','entropy','oracle'):
            contrasts.append(dict(drift=drift,**paired('selected-'+k,means['selected']-means[k])))
    write(ROOT/'selector_intervals.csv',contrasts)


if __name__=='__main__':
    run()

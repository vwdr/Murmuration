"""Choose a solver from held-out complex samples before consulting image truth."""
import csv
import numpy as np
import instrument as I
from aperture_audit import paired
from imaging_audit import SPLIT, observing, write
from imaging_solver import operator
from inverse_bench import fit, fourier, predict, SKIES
from inverse_cross import brightness_pair
from inverse_flights import STARTS, LAYOUTS, ROOT, track

FOLDS = 3
NAMES = ('phot','entropy')


def fold_ids(commands):
    """Block adjacent active integrations together to avoid splitting station errors."""
    mask = observing(commands[None])[0,SPLIT:]
    active = np.flatnonzero(mask.any(1))
    if len(active)<FOLDS:
        raise ValueError('Too few active integrations')
    labels = np.zeros(len(mask),int)
    for k,block in enumerate(np.array_split(active,FOLDS)):
        labels[block] = k
    return np.repeat(labels,mask.sum(1))


def validation(uv,vis,phot_jy,fold):
    """Return pooled complex prediction MSE in Jy², using only measured inputs."""
    residual = np.empty((len(NAMES),len(vis)),complex)
    if not np.array_equal(np.unique(fold),np.arange(FOLDS)):
        raise ValueError('Incomplete time blocks')
    for k in range(FOLDS):
        test = fold==k
        matrix = operator(uv[~test])
        basis = fourier(uv[test])
        for j,ridge in enumerate((1.,None)):
            image = fit(matrix,vis[~test],I.SIGMA,phot_jy,ridge)
            residual[j,test] = predict(basis,image)-vis[test]
    mse = np.mean(abs(residual)**2,axis=1)
    if not np.isfinite(mse).all():
        raise ArithmeticError('Invalid held-out prediction')
    return mse


def run():
    with (ROOT/'cross.csv').open() as stream:
        scores = {(int(r['seed']),r['layout'],int(r['target']),float(r['flux_jy']),int(r['draw'])):
                  np.array([float(r[m]) for m in NAMES]) for r in csv.DictReader(stream)}
    rows = []
    for seed in STARTS:
        for layout in LAYOUTS:
            fold = fold_ids(track(seed,layout)[1])
            for target in range(len(SKIES)):
                for flux,uv,_,spectra,phot in brightness_pair(seed,layout,target):
                    for draw,(vis,total) in enumerate(zip(spectra,phot,strict=True)):
                        mse = validation(uv,vis,total,fold)
                        choice = mse.argmin()
                        errors = scores[seed,layout,target,flux,draw]
                        rows.append(dict(seed=seed,layout=layout,target=target,flux_jy=flux,draw=draw,
                                         ridge_mse_jy2=mse[0],entropy_mse_jy2=mse[1],choice=NAMES[choice],
                                         correct=int(choice==errors.argmin()),selected=errors[choice],
                                         oracle=errors.min(),phot=errors[0],entropy=errors[1]))
        print(seed,len(rows))
    assert len(rows)==len(scores)
    write(ROOT/'selection.csv',rows)
    comparisons = []
    for layout in (*LAYOUTS,'both'):
        subset = [r for r in rows if layout=='both' or r['layout']==layout]
        means = {k:np.array([np.mean([r[k] for r in subset if r['seed']==s]) for s in STARTS])
                 for k in ('selected','phot','entropy','oracle','correct')}
        print(layout,{k:round(float(v.mean()),6) for k,v in means.items()})
        for baseline in ('phot','entropy','oracle'):
            comparisons.append(dict(layout=layout,**paired('selected-'+baseline,means['selected']-means[baseline])))
    write(ROOT/'selection_intervals.csv',comparisons)


if __name__=='__main__':
    run()

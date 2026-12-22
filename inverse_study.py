"""Paired photometry, sensitivity and reconstruction trials."""
import numpy as np
import instrument as I
from aperture_audit import paired
from imaging_audit import write
from imaging_solver import operator
from imaging_validation import PROBES_M
from inverse_bench import SKIES, NOISE_SCALES, clean, fit, fourier, predict, observe
from inverse_flights import STARTS, LAYOUTS, ROOT
from planning_images import restored

METHODS = ('ridge','phot','adaptive','entropy','clean')
PROBES = fourier(PROBES_M/I.WAVE)


def estimates(uv,matrix,vis,sigma_jy,phot_jy):
    yield 'ridge',fit(matrix,vis,sigma_jy),0
    constrained = fit(matrix,vis,sigma_jy,phot_jy)
    yield 'phot',constrained,0
    # Holding the prior precision constant requires lambda proportional to variance.
    ratio = (sigma_jy/I.SIGMA)**2
    yield 'adaptive',constrained if ratio==1 else fit(matrix,vis,sigma_jy,phot_jy,ratio),0
    yield 'entropy',fit(matrix,vis,sigma_jy,phot_jy,None),0
    components,count = clean(uv,vis,sigma_jy)
    yield 'clean',components,count


def run():
    rows = []
    for seed in STARTS:
        for layout in LAYOUTS:
            for target in range(len(SKIES)):
                uv,sky,signal,noise,phot = observe(seed,layout,target)
                matrix = operator(uv)
                truth = restored(sky)
                for scale in NOISE_SCALES:
                    for draw,(vis,total) in enumerate(zip(signal+scale*noise,phot,strict=True)):
                        for method,image,count in estimates(uv,matrix,vis,scale*I.SIGMA,total):
                            if image.sum()<=0:
                                raise ArithmeticError(f'Empty {method} map {seed} {layout} {target} {draw}')
                            error = np.linalg.norm(restored(image)-truth)
                            rms = np.sqrt(np.mean(abs(predict(PROBES,image-sky))**2))
                            assert np.isfinite([error,rms]).all()
                            rows.append(dict(seed=seed,layout=layout,target=target,scale=scale,draw=draw,
                                             method=method,phot_jy=total,error=error,flux_jy=image.sum(),
                                             mae_mjy=1000*abs(image.sum()-sky.sum()),probe_mjy=1000*rms,
                                             clean_iterations=count))
        print(seed,len(rows))
    write(ROOT/'trials.csv',rows)
    summarize(rows)


def summarize(rows):
    means,intervals = [],[]
    for scale in NOISE_SCALES:
        for metric in ('error','mae_mjy','probe_mjy'):
            by_release = {}
            for layout in LAYOUTS:
                for method in METHODS:
                    subset = [r for r in rows if r['scale']==scale and r['layout']==layout and r['method']==method]
                    values = np.array([np.mean([r[metric] for r in subset if r['seed']==s]) for s in STARTS])
                    by_release[layout,method] = values
                    means.append(dict(scale=scale,metric=metric,layout=layout,method=method,mean=values.mean()))
                    if metric=='error':
                        print(scale,layout,method,round(values.mean(),5))
                    if method!='ridge':
                        baseline = 'ridge' if method in ('phot','clean') else 'phot'
                        intervals.append(dict(scale=scale,metric=metric,layout=layout,
                            **paired(method+'-'+baseline,values-by_release[layout,baseline])))
            for method in METHODS:
                intervals.append(dict(scale=scale,metric=metric,layout=method,
                    **paired('compact-original',by_release['compact',method]-by_release['original',method])))
    write(ROOT/'means.csv',means)
    write(ROOT/'intervals.csv',intervals)


if __name__=='__main__':
    run()

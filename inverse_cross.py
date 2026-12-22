"""Cross lensed sky morphology with flux under paired noise and flight histories."""
import csv
import numpy as np
import instrument as I
from aperture_audit import paired
from imaging_audit import write, REPLAY_TOL
from imaging_solver import operator
from inverse_bench import SKIES, clean, fit, observe
from inverse_flights import STARTS, LAYOUTS, ROOT
from planning_images import restored

SOLVERS = ('phot','entropy','cleanF','clean')


def brightness_pair(seed,layout,target):
    """Scale only the source signal. Keep additive noise and photometer errors fixed."""
    uv,sky,signal,noise,phot = observe(seed,layout,target)
    nominal = SKIES[target][2]
    for _,_,flux in SKIES:
        yield flux,uv,sky*(flux/nominal),signal*(flux/nominal)+noise,phot+(flux-nominal)


def run():
    with (ROOT/'trials.csv').open() as stream:
        previous = {(int(r['seed']),r['layout'],int(r['target']),int(r['draw']),r['method']):float(r['error'])
                    for r in csv.DictReader(stream) if float(r['scale'])==1}
    rows,contrasts = [],[]
    for layout in LAYOUTS:
        for target,(radius,_,nominal) in enumerate(SKIES):
            errors = []
            for seed in STARTS:
                release = []
                for flux,uv,sky,spectra,phot in brightness_pair(seed,layout,target):
                    matrix = operator(uv)
                    truth = restored(sky)
                    draws = []
                    for draw,(vis,total) in enumerate(zip(spectra,phot,strict=True)):
                        maps = [fit(matrix,vis,I.SIGMA,total),fit(matrix,vis,I.SIGMA,total,None),
                                clean(uv,vis,I.SIGMA,total)[0],clean(uv,vis,I.SIGMA)[0]]
                        scores = [np.linalg.norm(restored(image)-truth) for image in maps]
                        for method,error in zip(SOLVERS,scores,strict=True):
                            if flux==nominal and method!='cleanF':
                                np.testing.assert_allclose(error,previous[seed,layout,target,draw,method],
                                                           atol=REPLAY_TOL,rtol=0)
                        draws.append(scores)
                        rows.append(dict(seed=seed,layout=layout,target=target,flux_jy=flux,draw=draw,
                                         **dict(zip(SOLVERS,scores,strict=True))))
                    release.append(np.mean(draws,0))
                errors.append(release)
            for index,(_,_,flux) in enumerate(SKIES):
                scores = np.array(errors)[:,index]
                ridge,mem,constrained,plain = scores.T
                print(layout,radius,flux,scores.mean(0))
                for name,delta in [('entropy-phot',mem-ridge),('cleanF-phot',constrained-ridge),
                                   ('cleanF-clean',constrained-plain)]:
                    contrasts.append(dict(layout=layout,radius_arcsec=radius,flux_jy=flux,
                                          **paired(name,delta)))
    write(ROOT/'cross.csv',rows)
    write(ROOT/'cross_intervals.csv',contrasts)


if __name__=='__main__':
    run()

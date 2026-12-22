"""Recompute the published rounded table from the recovered draw-level archive."""
import csv
from itertools import product
import numpy as np
from inverse_flights import ROOT, STARTS, LAYOUTS
from inverse_bench import SKIES, NOISE_SCALES
from inverse_study import METHODS
from imaging_audit import DRAWS

ROUND_TOL = 5.001e-6


def check():
    with (ROOT/'trials.csv').open() as stream:
        trials = list(csv.DictReader(stream))
    keys = {(int(r['seed']),r['layout'],int(r['target']),float(r['scale']),int(r['draw']),r['method'])
            for r in trials}
    assert len(trials)==len(keys)
    assert keys==set(product(STARTS,LAYOUTS,range(len(SKIES)),NOISE_SCALES,range(DRAWS),METHODS))
    with (ROOT/'summary.csv').open() as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary)==len(LAYOUTS)*len(METHODS)
    for row in summary:
        subset = [r for r in trials if r['layout']==row['layout'] and r['method']==row['method']]
        for column,metric,scale in [('shape_nominal','error',1.),('shape_quarter_noise','error',.25),
                                    ('flux_mae_mjy','mae_mjy',1.),('probe_rms_mjy','probe_mjy',1.)]:
            mean = np.mean([float(r[metric]) for r in subset if float(r['scale'])==scale])
            np.testing.assert_allclose(mean,float(row[column]),rtol=0,atol=ROUND_TOL)
    print(len(keys),'unique trials,',4*len(summary),'published means checked')


if __name__=='__main__':
    check()

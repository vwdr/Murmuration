"""Hold out both release IDs and morphology when auditing interval transfer."""
import csv
import numpy as np
from aperture_audit import paired
from imaging_audit import write
from inverse_flights import LAYOUTS
from reliability import CACHE, ROOT, STARTS, TARGETS
from reliability_maps import BRIGHT_FRACTION, MASS, Z

TRAIN, TEST = np.split(STARTS,2)


def pixels(seed,layout,target):
    with np.load(CACHE/f'{seed}-{layout}-{target}-1.npz') as maps:
        truth,std = maps['truth'],maps['std']
        bright = truth>=BRIGHT_FRACTION*truth.max()
        return (abs(maps['estimate']-truth)/std)[bright],std[bright]


def run():
    rows = []
    for layout in LAYOUTS:
        for held in TARGETS:
            # Equal weight per training sky and release rather than per bright pixel.
            groups = [pixels(s,layout,t)[0] for s in TRAIN for t in TARGETS if t!=held]
            scores = np.concatenate(groups)
            weights = np.concatenate([np.full(len(g),1/len(g)) for g in groups])
            order = scores.argsort()
            cutoff = scores[order[np.searchsorted(weights[order].cumsum(),MASS*weights.sum())]]
            for seed in TEST:
                error,std = pixels(seed,layout,held)
                rows.append(dict(seed=seed,target=held,layout=layout,threshold=cutoff,
                                 raw=np.mean(error<=Z),calibrated=np.mean(error<=cutoff),
                                 halfwidth_ujy=cutoff*std.mean()*1e6))
            print(layout,held,'cutoff',round(cutoff,2),'coverage',
                  round(float(np.mean([r['calibrated'] for r in rows[-len(TEST):]])),3))
    write(ROOT/'transfer.csv',rows)
    for k in ('raw','calibrated','halfwidth_ujy'):
        print(k,np.mean([r[k] for r in rows]))
    with (ROOT/'clean.csv').open() as stream:
        clean = list(csv.DictReader(stream))
    intervals = []
    for metric in ('model','unscaled','restored'):
        means = {n:np.array([np.mean([float(r[metric]) for r in clean if int(r['seed'])==s
                                      and int(r['scales'])==n]) for s in STARTS]) for n in (1,3)}
        intervals.append(paired(metric,means[3]-means[1]))
    write(ROOT/'clean_intervals.csv',intervals)


if __name__=='__main__':
    run()

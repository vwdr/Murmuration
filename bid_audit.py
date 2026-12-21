"""Compare positive bidders one at a time with common sensor errors."""
import csv
import numpy as np
from bid_study import (ROOT, STARTS, TARGETS, D, SURVEY_ARCSEC, SURVEY_WIDTH,
                       DRAW_COUNT, assignments, prepare, flight, measure, paired, write)


def run():
    with (ROOT/'trials.csv').open() as stream:
        baseline = {(int(r['target']),int(r['start'])):float(r['error'])
                    for r in csv.DictReader(stream) if r['policy']=='short'}
    batch = prepare(STARTS,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    trials,rankings = [],[]
    for target in range(len(TARGETS)):
        bids,roles = assignments(batch,STARTS,target)
        releases,vehicles = np.nonzero(roles['independent'])
        seeds = STARTS[releases]
        paths,commands,gains,_ = flight(tuple(field[releases] for field in batch),seeds,
                                        vehicles[:,None]==np.arange(D.N))
        for j,(seed,index,vehicle) in enumerate(zip(seeds,releases,vehicles,strict=True)):
            error = measure(paths[j],commands[j],gains[j],seed,target,DRAW_COUNT)[0]
            trials.append(dict(target=target,start=seed,vehicle=vehicle,
                               predicted=bids[index,vehicle],retained=int(roles['exchange'][index,vehicle]),
                               realized=baseline[target,seed]-error))
        for seed in STARTS:
            offers = [r for r in trials if r['start']==seed and r['target']==target]
            if len(offers)<2:
                continue
            best = max(offers,key=lambda r:r['predicted'])
            gains = np.array([r['realized'] for r in offers])
            rankings.append(dict(target=target,start=seed,offers=len(offers),
                                 top=best['realized'],uniform=gains.mean(),best=gains.max()))
        subset = [r for r in rankings if r['target']==target]
        print(target,paired('top bid minus uniform gain',np.array([r['top']-r['uniform'] for r in subset])))
        print('Highest bid was best',sum(r['top']==r['best'] for r in subset),'of',len(subset))
    write(ROOT/'switches.csv',trials)
    write(ROOT/'rankings.csv',rankings)


if __name__=='__main__':
    run()

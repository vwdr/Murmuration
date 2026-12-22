"""Does a measured source shape improve over a uniform flux prior?"""
import csv
import numpy as np
import instrument as I
from aperture_audit import paired
from imaging_solver import operator
from imaging_audit import write
from inverse_bench import PHOT_SIGMA_JY
from inverse_flights import LAYOUTS
from missing_burns import branches, DRAWS, ACTIONS, risk
from missing_entropy import ROOT, METRIC, information
from reliability import STARTS, TARGETS, FLUX_JY


def run():
    rows,intervals = [],[]
    for layout in LAYOUTS:
        with (ROOT/f'{layout}_branches.csv').open() as stream:
            scores = list(csv.DictReader(stream))
        delta = []
        for seed in STARTS:
            phot = np.random.default_rng([seed,917]).normal(FLUX_JY,PHOT_SIGMA_JY,DRAWS)
            uniform = []
            for _,samples,*_ in branches(seed,layout):
                gram = information(operator(samples[1]/I.WAVE))+PHOT_SIGMA_JY**-2
                uniform.append([risk(gram,np.full(len(gram),f/len(gram))) for f in phot])
            flat = np.argmin(uniform,axis=0)
            gains = []
            for target in TARGETS:
                for draw,index in enumerate(flat):
                    case = [r for r in scores if int(r['seed'])==seed and r['target']==target
                            and int(r['draw'])==draw]
                    assert tuple(r['action'] for r in case)==ACTIONS[:-1]
                    chosen = np.argmin([float(r['predicted_ujy2']) for r in case])
                    gain = float(case[index]['actual_ujy2'])-float(case[chosen]['actual_ujy2'])
                    gains.append(gain)
                    rows.append(dict(layout=layout,seed=seed,target=target,draw=draw,flat=ACTIONS[index],
                                     conditioned=ACTIONS[chosen],gain_ujy2=gain))
            delta.append(np.mean(gains))
        intervals.append(paired(layout,np.array(delta)))
        print(intervals[-1])
    write(ROOT/'flat.csv',rows)
    write(ROOT/'flat_intervals.csv',intervals)


if __name__=='__main__':
    run()

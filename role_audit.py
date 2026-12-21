"""Release-paired contrasts and an audit of individual versus joint credit."""
import csv
import numpy as np
from mixed_roles import (ROOT,CACHE,TEST,TARGETS,D,prepare,SURVEY_ARCSEC,SURVEY_WIDTH,
                         flight,measure,DRAW_COUNT,write)
from aperture_audit import paired


def run():
    with (ROOT/'trials.csv').open() as stream:
        trials = list(csv.DictReader(stream))
    batch = prepare(TEST,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    contrasts,interactions = [],[]
    for target in range(len(TARGETS)):
        def series(policy,key):
            rows = [row for row in trials if int(row['target'])==target and row['policy']==policy]
            np.testing.assert_array_equal([int(row['start']) for row in rows],TEST)
            return np.array([float(row[key]) for row in rows])

        for key in ('error','matched'):
            for policy in ('short','long','shuffled','split'):
                delta = series('local',key)-series(policy,key)
                contrast = paired(f'{target} local minus {policy} {key}',delta)
                contrasts.append(dict(**contrast,wins=int((delta<0).sum()),ties=int((delta==0).sum())))
        with np.load(CACHE/f'{target}-local.npz') as saved:
            chosen = saved['roles']
        releases,vehicles = np.nonzero(chosen)
        print('Target',target,'mixed releases',np.count_nonzero(chosen.any(1)))
        if not len(releases):
            continue
        single = vehicles[:,None]==np.arange(D.N)
        paths,commands,gains,_ = flight(tuple(field[releases] for field in batch),TEST[releases],single)
        baseline = series('short','error')
        joint = baseline-series('local','error')
        for j,release in enumerate(releases):
            error = measure(paths[j],commands[j],gains[j],TEST[release],target,DRAW_COUNT)[0]
            individual = baseline[release]-error
            if chosen[release].sum()==1:
                np.testing.assert_allclose(individual,joint[release],atol=1e-9,rtol=0)
            interactions.append(dict(target=target,start=TEST[release],vehicle=vehicles[j],
                                     n_long=chosen[release].sum(),individual=individual,
                                     collective=joint[release]))
    write(ROOT/'paired.csv',contrasts)
    write(ROOT/'individual.csv',interactions)
    for row in contrasts:
        print('{contrast} {mean:.5f} [{lo:.5f}, {hi:.5f}]'.format(**row))


if __name__=='__main__':
    run()

"""Re-fly the largest image penalty from exchanging bids."""
import csv
import numpy as np
from bid_study import (ROOT,CACHE,STARTS,TARGETS,SURVEY_ARCSEC,SURVEY_WIDTH,
                       prepare,assignments,flight,measure,DRAW_COUNT,CUT)
from mixed_roles import observing,SPLIT,sky
from planning_images import observe
from planning_movie import replay

LABELS = ('Truth','All short','One hop','Independent')
POLICIES = ('short','exchange','independent')
ERROR_TOL = 1e-9


def render():
    with (ROOT/'trials.csv').open() as stream:
        errors = {(int(row['target']),int(row['start']),row['policy']):float(row['error'])
                  for row in csv.DictReader(stream)}
    target,seed = max(((t,s) for t in range(len(TARGETS)) for s in STARTS),
                      key=lambda pair:errors[*pair,'exchange']-errors[*pair,'independent'])
    print('Release',seed,'target',target)
    batch = prepare([seed],SURVEY_ARCSEC,False,SURVEY_WIDTH)
    _,roles = assignments(batch,[seed],target)
    replay_roles(batch,roles,target,seed,errors,POLICIES,LABELS,'One hop',
                 CACHE/'Murmuration-Bids.mp4',ROOT/'Bids')


def replay_roles(batch,roles,target,seed,errors,policies,labels,controller,master,destination):
    """Verify all three flight scores and track the second policy's spacecraft."""
    selected = np.concatenate([roles[p] for p in policies])
    paths,commands,gains,_ = flight(tuple(np.repeat(field,len(policies),axis=0) for field in batch),
                                    [seed]*len(policies),selected)
    spectra,counts,expected = [],[],[]
    for j,policy in enumerate(policies):
        args = paths[j],commands[j],gains[j],seed,target
        error = measure(*args,DRAW_COUNT)[0]
        print(policy,np.flatnonzero(selected[j]),error)
        np.testing.assert_allclose(error,errors[target,seed,policy],rtol=0,atol=ERROR_TOL)
        expected.append(measure(*args,1)[0])
        orbit = np.pad(paths[j,...,:7],((CUT,0),(0,0),(0,0)))
        spectra.append(observe(orbit,commands[j],gains[j],seed,*TARGETS[target],slice(SPLIT-CUT,None)))
        samples = observing(commands[j:j+1])[0,CUT:].sum(-1)
        samples[:SPLIT-CUT] = 0
        counts.append(samples.cumsum())
    truth = sky(target)[0]

    def verify(index,estimate):
        np.testing.assert_allclose(np.linalg.norm(estimate-truth),expected[index],rtol=0,atol=ERROR_TOL)

    replay(paths,paths[...,7:11],np.stack(counts),spectra,truth,verify,labels,seed,
           controller,master,destination)


if __name__=='__main__':
    render()

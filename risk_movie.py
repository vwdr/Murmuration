"""Show the largest loss incurred by declining tentative long roles."""
import csv
from bid_movie import replay_roles
from risk_study import ROOT,STARTS,TARGETS,SURVEY_ARCSEC,SURVEY_WIDTH,prepare,decide
from risk_credit import CACHE

POLICIES = ('short','cautious','repeated')
LABELS = ('Truth','All short','Cautious','Repeated training')


def render():
    with (ROOT/'trials.csv').open() as stream:
        errors = {(int(row['target']),int(row['start']),row['policy']):float(row['error'])
                  for row in csv.DictReader(stream)}
    target,seed = max(((t,s) for t in range(len(TARGETS)) for s in STARTS),
                      key=lambda pair:errors[*pair,'cautious']-errors[*pair,'repeated'])
    print('Release',seed,'target',target)
    batch = prepare([seed],SURVEY_ARCSEC,False,SURVEY_WIDTH)
    roles,_,_ = decide(batch,[seed],target)
    CACHE.mkdir(exist_ok=True,parents=True)
    replay_roles(batch,roles,target,seed,errors,POLICIES,LABELS,'Cautious',
                 CACHE/'Murmuration-Risk.mp4',ROOT/'Risk')


if __name__=='__main__':
    render()

"""Diagnostic selector with hindsight on geometry and an independent noise check."""
import numpy as np
from mixed_roles import (D,ROOT,TEST,TARGETS,SURVEY_ARCSEC,SURVEY_WIDTH,prepare,flight,
                         measure,write,DRAW_COUNT)
from aperture_audit import paired


def run():
    batch = prepare(TEST,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    first = np.empty((D.N+1,len(TEST),len(TARGETS)))
    repeated = np.empty_like(first)
    for index in range(D.N+1):
        roles = np.broadcast_to(np.arange(D.N)==index-1,(len(TEST),D.N))
        paths,commands,gains,_ = flight(batch,TEST,roles)
        for j,seed in enumerate(TEST):
            for target in range(len(TARGETS)):
                args = paths[j],commands[j],gains[j],seed,target
                first[index,j,target] = measure(*args,1)[0]
                repeated[index,j,target] = measure(*args,DRAW_COUNT,first_draw=1)[0]
        print('Scored vehicle',index-1)
    trials = []
    for target in range(len(TARGETS)):
        choice = first[:,:,target].argmin(0)
        baseline = repeated[0,:,target]
        selected = repeated[choice,np.arange(len(TEST)),target]
        print(target,paired('reference minus short',selected-baseline))
        for j,seed in enumerate(TEST):
            trials.append(dict(target=target,start=seed,vehicle=choice[j]-1,
                               short=baseline[j],selected=selected[j]))
    write(ROOT/'reference.csv',trials)


if __name__=='__main__':
    run()

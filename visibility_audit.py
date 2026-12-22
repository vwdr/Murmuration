"""Test every individual switch before voting can hide a credit prediction failure."""
import numpy as np
from mixed_roles import D,flight,measure,DRAW_COUNT,write
from aperture_audit import paired
from visibility_credit import ROOT,TARGETS,MODELS,survey_batch,inputs,predicted_gains

AUDIT = np.arange(106000,106040)


def run():
    offers,contrasts = [],[]
    for target in range(len(TARGETS)):
        batch = survey_batch(AUDIT,target)
        cues,_ = inputs(batch,AUDIT,target)
        forecasts = predicted_gains(cues,target)
        errors = np.empty((len(AUDIT),D.N+1))
        for case in range(D.N+1):
            roles = np.broadcast_to(np.arange(D.N)==case-1,(len(AUDIT),D.N))
            paths,commands,gains,_ = flight(batch,AUDIT,roles)
            for j,seed in enumerate(AUDIT):
                errors[j,case] = measure(paths[j],commands[j],gains[j],seed,target,DRAW_COUNT)[0]
            print(target,'long vehicle',case-1,'error',errors[:,case].mean())
        realized = errors[:,:1]-errors[:,1:]
        for j,seed in enumerate(AUDIT):
            for vehicle in range(D.N):
                offers.append(dict(target=target,start=seed,vehicle=vehicle,
                                   realized=realized[j,vehicle],power_jy2=cues['signal'][j,vehicle,-1],
                                   **{name:forecasts[name][j,vehicle] for name in MODELS}))
        losses = {name:abs(forecasts[name]-realized).mean(1) for name in MODELS}
        for control in ('history','position'):
            contrasts.append(paired(f'{target} signal minus {control} MAE',losses['signal']-losses[control]))
        print(target,'mean absolute prediction errors',{key:float(val.mean()) for key,val in losses.items()})
    write(ROOT/'offers.csv',offers)
    write(ROOT/'prediction.csv',contrasts)


if __name__=='__main__':
    run()

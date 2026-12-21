"""New correlated station and thermal draws on fixed archived trajectories."""
import csv
import numpy as np
from local_study import OUT,TRUTH,GRID,predict,coords,fit,D,I

FIXED = ('fixed_flock','fixed_science','fixed_ensemble')
REPS = 24


def noise(seed):
    g = np.random.default_rng([seed,920])
    path = g.normal(size=(REPS,D.STEPS,D.N))*50e-6
    phase = np.exp(2j*np.pi*(path[...,D.I]-path[...,D.J])/I.WAVE)
    a,b = g.normal(size=(2,len(TRUTH),REPS,D.STEPS,len(D.I)))
    return phase,I.SIGMA*(a+1j*b)


def run(label="prior",starts=range(70000,70064),modes=FIXED,width=1.,output="repeat"):
    rows = []
    for mode in modes:
        with np.load(OUT/f'{label}-{mode}.npz') as saved:
            b = D.baselines(saved['h'])
            mask = saved['mask']
        q = coords((b[:,1:]+b[:,:-1])/2)
        end = coords(b)
        sky = []
        for r in TRUTH:
            v = predict(r,end,width)
            sky.append(.15*(v[:,1:]+4*predict(r,q,width)+v[:,:-1])/6)
        sky = np.array(sky)
        templates = np.stack([predict(r,q) for r in GRID])
        for i,seed in enumerate(starts):
            phase,thermal = noise(seed)
            data = sky[:,i,None]*phase+thermal
            v = templates[:,i][:,mask[i]]
            projected = (data[:,:,mask[i]]@v.conj().T).real
            scores = np.maximum(projected,0)**2/(abs(v)**2).sum(-1)
            estimate,flag = fit(scores,GRID)
            for r,values,flags in zip(TRUTH,estimate,flag):
                rows.append(dict(mode=mode,seed=seed,radius=r,mae_mas=1000*np.mean(abs(values-r)),
                                 bias_mas=1000*np.mean(values-r),flags=sum(flags)))
        print(mode,[round(np.mean([x['mae_mas'] for x in rows if x['mode']==mode and x['radius']==r]),5)
                    for r in TRUTH])
    with (OUT/(output+'.csv')).open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run()

"""Paired fleet experiment. Scoring sees global data only after all actions."""
import csv
from pathlib import Path
import numpy as np
import dynamics as D
import instrument as I
from local_flock import fly, response, SCIENCE, BUDGET
from radius import coords, predict, fit, station_phase
from round2 import audit

OUT = Path('runs/local')
MODES = ['coast','flock','science','wrong','unaligned','unspaced','fixed_flock','fixed_science',
         'survey11','survey22','survey33']
TRUTH = [.547,.638,.731]
GRID = np.arange(.45,.821,.01)


def observing(u):
    on = np.linalg.norm(u,axis=-1)<1e-10
    return on[...,D.I] & on[...,D.J] & SCIENCE[None,:u.shape[1],None]


def metrics(h,u,g,mask):
    b = D.baselines(h)
    mid = (b[:,1:]+b[:,:-1])/2
    fuel = (D.MASS-h[:,-1,:,6])*1000
    rel,ok = D.edges(h[:,-1])
    err = np.linalg.norm(rel[...,3:],axis=-1)
    gap = audit(h,u)
    for i in range(len(h)):
        cell = np.rint(mid[i][mask[i],:2]*I.FIELD/I.WAVE).astype(int)
        sign = (cell[:,0]<0)|((cell[:,0]==0)&(cell[:,1]<0))
        cell[sign] *= -1
        yield dict(min_m=gap[i],fuel_g=fuel[i].sum(),max_g=fuel[i].max(),
                   pairs=mask[i].sum(),cells=len(np.unique(cell,axis=0)),
                   proxy=response(mid[i])[mask[i]].mean(),gain=g[i].mean(),
                   end_neighbors=ok[i].sum()/D.N,
                   end_alignment=np.exp(-.5*(err[i][ok[i]]/.1)**2).mean(),
                   end_radius_m=np.linalg.norm(h[i,-1,:,:3]-h[i,-1,:,:3].mean(0),axis=1).mean())


def score(h,mask,seeds):
    """Motion-averaged observations vs midpoint templates with profiled flux."""
    b = D.baselines(h)
    mid = coords((b[:,1:]+b[:,:-1])/2)
    ends = coords(b)
    phase = np.stack([station_phase(s,50) for s in seeds])
    data = []
    for width in (1.,1.35):
        for j,r in enumerate(TRUTH):
            v = predict(r,ends,width)
            signal = (v[:,1:]+v[:,:-1]+4*predict(r,mid,width))/6
            noise = np.stack([np.random.default_rng([s,812,j]).normal(size=(2,D.STEPS,len(D.I))) for s in seeds])
            data.append(mask*(.15*signal*phase+I.SIGMA*(noise[:,0]+1j*noise[:,1])))
    data = np.stack(data)
    scores = []
    for r in GRID:
        v = predict(r,mid)*mask
        power = (abs(v)**2).sum((1,2))
        dot = np.einsum('kbtp,btp->kb',data,v.conj()).real
        scores.append(np.maximum(dot,0)**2/power)
    return fit(np.stack(scores,-1),GRID)


def run(modes=MODES,starts=range(69000,69048),label='paired',noise=1.):
    OUT.mkdir(parents=True,exist_ok=True)
    states,valid,rows = [],[],[]
    for mode in modes:
        h,u,g = fly(mode,starts,noise)
        mask = observing(u)
        states.append(h)
        valid.append(mask)
        group = [dict(mode=mode,seed=s,**m) for s,m in zip(starts,metrics(h,u,g,mask))]
        rows.extend(group)
        print(mode,'breaches',sum(m['min_m']<D.KEEP for m in group),'min',min(m['min_m'] for m in group),
              'fuel',np.mean([m['fuel_g'] for m in group]),flush=True)
        np.savez_compressed(OUT/f'{label}-{mode}.npz',h=h,u=u,mask=mask)
    estimated,flag = score(np.concatenate(states),np.concatenate(valid),list(starts)*len(modes))
    for i,row in enumerate(rows):
        for w,name in enumerate(['matched','wide']):
            vals = estimated[3*w:3*w+3,i]
            row[name+'_mas'] = np.mean(abs(vals-TRUTH))*1000
            row[name+'_flags'] = flag[3*w:3*w+3,i].sum()
            for j,v in enumerate(vals):
                row[f'{name}_{j}_arcsec'] = v
    with (OUT/(label+'.csv')).open('w') as f:
        wr = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
    for mode in modes:
        print(mode,*(round(np.mean([r[k] for r in rows if r['mode']==mode]),4)
                     for k in ['proxy','cells','matched_mas','wide_mas','matched_flags']))


if __name__=='__main__':
    run()

"""Fresh starts. Compare link forecasts on one path before changing guidance."""
import numpy as np
from network import Tracker, neighbors, I
from network_study import ROOT,prepare,fly,clean,score,sky_frame,write,CUT,D,audit,observing


def paired(batch,d):
    eps,links = batch[4:6]
    n = len(links)
    pooled = Tracker(n,pooled=True)
    sums = np.zeros(n)
    for k in range(CUT,D.STEPS):
        obs = d['h'][:,k].copy()
        obs[...,:6] += eps[:,k]
        ids,eligible,heard,_ = neighbors(obs,links[:,k])
        p = pooled.update(ids,eligible,heard)
        if k%4==0:
            future = np.stack([links[:,k+t][np.arange(n)[:,None,None],I,ids] for t in (1,2,3)],-2)
            sums += (((p-future)**2)*heard[...,None,:]).sum((1,2,3))
    diag = d['diagnostics'].sum(1)
    return np.column_stack([diag[:,:2],sums])/diag[:,2:3]


def run():
    seeds = range(90000,90032)
    batch = prepare(seeds,.707,True,1.15)
    idx = np.random.default_rng(902).integers(len(seeds),size=(20000,len(seeds)))
    rows,flights = [],[]
    for case,scenario in [('clean',clean(batch)),('burst',batch)]:
        ref = fly(scenario,'collective')
        combined = fly(scenario,'collective',pooled=True)
        flights.extend([ref,combined])
        values = paired(scenario,ref)
        delta = values[:,2]-values[:,1]
        print(case,'per ID, persistence, pooled',values.mean(0),'change',delta.mean(),
              np.quantile(delta[idx].mean(1),[.025,.975]))
        for s,(identity,sticky,pool) in zip(seeds,values):
            rows.append(dict(case=case,start=s,identity=identity,persistence=sticky,pooled=pool))
    h,u,g = [np.concatenate([d[key] for d in flights]) for key in ('h','u','gains')]
    gaps = audit(h,u).reshape(2,2,-1)
    print('Min gap, pairs',gaps.min(),observing(u)[:,CUT:].sum((1,2)).min())
    r,_,flag = score(sky_frame(h,True),u,starts=seeds,target=.707,source_width=1.15,voltage=g)
    errors = 1000*abs(r-.707).mean(1).reshape(2,2,-1)
    for j in range(2):
        diff = errors[j,1]-errors[j,0]
        print('Pooled minus original MAE',diff.mean(),np.quantile(diff[idx].mean(1),[.025,.975]))
        for i in range(len(seeds)):
            rows[j*len(seeds)+i].update(raw_mas=errors[j,0,i],pool_mas=errors[j,1,i],
                                        gap_m=gaps[j,:,i].min(),flags=flag.reshape(2,2,-1,8)[j,:,i].sum())
    write(ROOT/'pooling.csv',rows)


if __name__=='__main__':
    run()

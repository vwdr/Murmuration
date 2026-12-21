"""Fresh target-crossover experiment. Reuse a trajectory's templates across skies."""
import numpy as np
from adaptive_study import OUT, D, CUT, GRID, observing, write, predict, coords, profile, audit
from adaptive import fly, measurements, branch
from adaptive_repeat import EXTENDED, REPS, draw

TARGETS = [.547,.731]
START = 74000
SEEDS = range(START,START+128)
FOLDER = OUT/'swap'


def score(h,u):
    b = D.baselines(h[:,CUT:])
    q = coords((b[:,1:]+b[:,:-1])/2)
    edge = coords(b)
    mask = observing(u)[:,CUT:]
    sky = []
    for radius in TARGETS:
        v = predict(radius,edge,1.35)
        sky.append(.15*(v[:,1:]+4*predict(radius,q,1.35)+v[:,:-1])/6)
    data = []
    for i in range(len(h)):
        phase,noise = draw(i,START)
        data.append(np.concatenate([((phase*s[i]+noise)*mask[i]).reshape(REPS,-1) for s in sky]))
    data = np.stack(data)
    scores = np.empty((len(h),2*REPS,len(EXTENDED),len(GRID)))
    for j,width in enumerate(EXTENDED):
        v = np.stack([(predict(r,q,width)*mask).reshape(len(h),-1) for r in GRID],axis=-1)
        dots = (data@v.conj()).real
        scores[:,:,j] = np.maximum(dots,0)**2/(abs(v)**2).sum(1)[:,None]
    return profile(scores,EXTENDED)


def run():
    FOLDER.mkdir(parents=True,exist_ok=True)
    ref,base,_ = fly('fixed_ensemble',SEEDS)
    rows = []
    for target in [None,*TARGETS]:
        if target is None:
            h,u = ref,base
        else:
            vis = measurements(ref[:,:CUT+1],SEEDS,target,1.35)
            h,u,w,_ = branch(ref,base,SEEDS,vis)
            np.savez_compressed(FOLDER/f'{target}.npz',h=h,u=u,weights=w)
        gap = audit(h,u)
        print('steering target',target,'min range',gap.min(),flush=True)
        radii,widths,flags = score(h,u)
        for j,r in enumerate(TARGETS):
            group = slice(j*REPS,(j+1)*REPS)
            label = 'static' if target is None else ('correct' if r==target else 'swapped')
            for i,seed in enumerate(SEEDS):
                rows.append(dict(seed=seed,mode=label,radius=r,steer=target,
                     mae_mas=1000*abs(radii[i,group]-r).mean(),flags=flags[i,group].sum(),
                     width_fit=widths[i,group].mean(),min_m=gap[i],
                     fuel_g=(D.MASS-h[i,-1,:,6]).sum()*1000,pairs=observing(u[i:i+1])[:,CUT:].sum()))
        write(FOLDER/'trials.csv',rows)
    return rows


def summarize(rows):
    def get(mode):
        d = {(int(x['seed']),float(x['radius'])):float(x['mae_mas']) for x in rows if x['mode']==mode}
        return np.array([[d[i,r] for r in TARGETS] for i in SEEDS])
    results = []
    a = get('correct')
    for mode in ('static','swapped'):
        b = get(mode)
        d = (a-b).mean(1)
        boot = np.random.default_rng(79100).choice(d,(10000,len(d))).mean(1)
        lo,hi = np.quantile(boot,[.0125,.9875])
        results.append(dict(base=mode,correct=a.mean(),baseline=b.mean(),mean=d.mean(),
                            low=lo,high=hi,improved=sum(d<0)))
        print(mode,results[-1],a.mean(0),b.mean(0))
    write(FOLDER/'effects.csv',results)


if __name__=='__main__':
    summarize(run())

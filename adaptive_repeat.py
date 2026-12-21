"""Conditional repeat measurements on the original wide-case held trajectories."""
import numpy as np
from adaptive_study import OUT, WIDTHS, GRID, RADIUS, CUT, D, coords, predict, profile, observing, write
from local_stats import paired
import instrument as I

REPS = 16
EXTENDED = np.arange(4,23)/10


def draw(i,start=73000):
    rng = np.random.default_rng([start+i,941])
    phase = rng.normal(size=(REPS,D.STEPS-CUT,D.N))*50e-6
    phasors = np.exp(2j*np.pi*(phase[...,D.I]-phase[...,D.J])/I.WAVE)
    a,b = rng.normal(size=(2,*phasors.shape))
    return phasors,I.SIGMA*(a+1j*b)


def repeat(folder,key):
    with np.load(folder/(key+'.npz')) as f:
        h,u = f['h'],f['u']
    mask = observing(u)[:,CUT:]
    n = len(h)
    b = D.baselines(h[:,CUT:])
    q = coords((b[:,1:]+b[:,:-1])/2)
    edge = predict(RADIUS,coords(b),1.35)
    sky = .15*(edge[:,1:]+edge[:,:-1]+4*predict(RADIUS,q,1.35))/6
    data = []
    for i in range(n):
        phase,noise = draw(i)
        data.append(((phase*sky[i]+noise)*mask[i]).reshape(REPS,-1))
    data = np.stack(data)
    scores = np.empty((n,REPS,len(EXTENDED),len(GRID)))
    for j,width in enumerate(EXTENDED):
        # Assemble a width slice to reuse templates across all noise draws.
        v = np.stack([(predict(r,q,width)*mask).reshape(n,-1) for r in GRID],axis=-1)
        dot = (data@v.conj()).real
        scores[:,:,j] = np.maximum(dot,0)**2/(abs(v)**2).sum(1)[:,None]
    out = []
    for name,z,widths in [('original',scores[:,:,2:15],WIDTHS),('expanded',scores,EXTENDED)]:
        r,w,flag = profile(z,widths)
        for i in range(n):
            out.append(dict(mode='static' if key=='static' else 'adapt',grid=name,seed=i+73000,
                            mae_mas=1000*abs(r[i]-RADIUS).mean(),width=w[i].mean(),flags=flag[i].sum()))
    return out


if __name__=='__main__':
    folder = OUT/'held'
    rows = []
    for key in ['static','adapt1.35']:
        print('Scoring',key,flush=True)
        rows.extend(repeat(folder,key))
    write(folder/'repeat.csv',rows)
    for name in ('original','expanded'):
        subset = [r for r in rows if r['grid']==name]
        print(name,paired(subset,'mae_mas','adapt','static'))
        for mode in ('adapt','static'):
            print(mode,'flags',sum(r['flags'] for r in subset if r['mode']==mode))

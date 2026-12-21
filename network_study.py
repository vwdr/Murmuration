"""Direct comparisons on a held set of burst and clean releases."""
import numpy as np
import torch
from network_flight import ROOT,CACHE,Policy,LEARNERS,prepare,fly,D,CUT,L
from network_train import clean
from memory_study import SKIES,sky_frame,observing,audit,write,BUDGET
from evaluate_flock import score
from instrument import ARC

STARTS = range(88000,88016)
POLICIES = [('fisher',0),('link',0),('collective',0)]+[
    (mode,seed) for mode in ('bc','nominal','robust') for seed in LEARNERS]


def actors():
    models = {}
    with np.load(ROOT/'actors.npz') as params:
        for mode,seed in POLICIES:
            if seed:
                net = Policy()
                net.load_state_dict({k:torch.from_numpy(params[f'{mode}{seed}.{k}'])
                                     for k in net.state_dict()})
                models[mode,seed] = net.eval()
    return models


@torch.no_grad()
def simulate():
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True,parents=True)
    models = actors()
    rows = []
    for r in SKIES:
        traces = []
        for angle in (0,90):
            batch = prepare(STARTS,r,bool(angle),1.15)
            for label,scenario in [('clean',clean(batch)),('burst',batch)]:
                for mode,seed in POLICIES:
                    d = fly(scenario,mode,models.get((mode,seed)))
                    h,u = d['h'],d['u']
                    np.testing.assert_array_equal(h[:,:CUT+1],batch[0])
                    np.testing.assert_array_equal(u[:,:CUT],batch[1])
                    fuel = D.MASS-h[:,-1,:,6]
                    if fuel.max()>BUDGET+1e-10:
                        raise ValueError('Fuel budget')
                    gap = audit(h,u)
                    mask = observing(u)[:,CUT:]
                    diag = d['diagnostics'].sum(1)
                    for i,s in enumerate(STARTS):
                        rows.append(dict(radius=r,angle=angle,case=label,mode=mode,seed=seed,start=s,
                            gap_m=gap[i],fuel_g=fuel[i].sum()*1000,pairs=mask[i].sum(),
                            isolated=d['isolated'][i],overrides=d['overrides'][i],shared=d['shared'][i],
                            brier_sum=diag[i,0],persist_sum=diag[i,1],opportunities=diag[i,2],
                            forecast_mae=diag[i,3]/12,voltage=d['gains'][i][mask[i]].mean(),
                            rms_arcsec=np.sqrt((d['angles'][i]**2).mean())/ARC))
                    traces.append(d)
                print(r,angle,label,len(rows))
        np.savez(CACHE/f'{r}.npz',**{k:np.concatenate([d[k] for d in traces])
                for k in ('h','u','angles','gains','diagnostics')})
    write(CACHE/'audit.csv',rows)
    return rows


def evaluate(rows):
    results = []
    for target in SKIES:
        with np.load(CACHE/f'{target}.npz') as f:
            h,u,g = f['h'],f['u'],f['gains']
        h[len(h)//2:] = sky_frame(h[len(h)//2:],True)
        results.append(score(h,u,starts=STARTS,target=target,source_width=1.15,voltage=g))
    radius,width,flag = (np.concatenate(a) for a in zip(*results))
    np.savez_compressed(ROOT/'fits.npz',radius=radius,width=width,flag=flag)
    for i,row in enumerate(rows):
        row.update(mae_mas=1000*abs(radius[i]-float(row['radius'])).mean(),flags=int(flag[i].sum()))
    write(ROOT/'trials.csv',rows)


if __name__=='__main__':
    evaluate(simulate())

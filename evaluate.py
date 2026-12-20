"""Matched initial conditions and matched visibility noise for every controller."""
import csv
from pathlib import Path
import numpy as np
import torch
import dynamics as D
import instrument as inst
from learn import load, tensor

STARTS = range(30000,30032)
RUNS = Path('runs')


@torch.no_grad()
def simulate(name, seeds, log=None):
    from guidance import shield
    protected = name.startswith(("guard-","long-"))
    horizon = 3600 if name.startswith("long-") else 1800
    name = name.removeprefix("guard-").removeprefix("long-")
    y = D.initial(seeds)
    actor = None if name in ('drift','expert','rotate') else load(name)
    history, utility, actions = [y], [], []
    for step in range(D.STEPS):
        if name=='drift':
            u = np.zeros_like(y[...,:3])
        elif name=='rotate':
            u = D.rotate(y, history[0], step*D.DT)
        elif name=='expert':
            u = D.teacher(*D.edges(y))
        else:
            u = D.limit(actor(tensor(y)).numpy().astype(float))
        if protected: u = shield(y,u,log,horizon)
        z = D.propagate(y,u)
        history.append(z)
        utility.append(D.reward(y,z,u))
        actions.append(u)
        y = z
    return np.stack(history,1),np.stack(actions,1),np.sum(utility,0)


def metrics(h, u, seed):
    sky,uv,v = inst.observe(h,seed)
    dirty = inst.dirty(uv,v)
    # Cosine similarity penalizes sidelobes and ignores arbitrary display gains.
    similarity = np.sum(sky*dirty)/np.sqrt(np.sum(sky**2)*np.sum(dirty**2))
    gap = D.closest(h[:-1],h[1:]).min()
    rel, ok = D.edges(h)
    nn = D.norm(rel[-1,:,0,:3])[:,0]
    cells = np.round(uv.reshape(-1,2)*inst.FIELD)
    return dict(min_m=gap, violation=int(gap<D.KEEP),
                isolated_fraction=(~ok.any(-1)).mean(),
                end_nn_m=np.where(ok[-1,:,0],nn,np.nan).mean() if ok[-1,:,0].all() else '',
                fuel_g=(D.MASS-h[-1,:,6]).sum()*1000,
                dv_max=np.max(D.VE*np.log(D.MASS/h[-1,:,6])),
                saturation=(D.norm(u)>.9999).mean(),
                cells=len(np.unique(np.vstack([cells,-cells]),axis=0)),cosine=similarity)


if __name__=='__main__':
    RUNS.mkdir(exist_ok=True)
    rows = []
    for policy in ['drift','expert','bc','cold','warm','survey']:
        group = []
        for model in ([policy] if policy in ('drift','expert','rotate') else [policy+str(i) for i in (11,22,33)]):
            histories, actions, rewards = simulate(model, STARTS)
            for i,seed in enumerate(STARTS):
                row = dict(model=model,seed=seed,utility=rewards[i],
                           **metrics(histories[i],actions[i],seed))
                group.append(row)
                if i==0:
                    np.savez_compressed(RUNS/(model+'-flight.npz'),y=histories[i],u=actions[i])
        rows.extend(group)
        print(policy,len(group),{k:round(float(np.mean([r[k] for r in group])),5)
              for k in ('utility','min_m','violation','isolated_fraction','fuel_g','cells','cosine')},flush=True)
    with open(RUNS/'scores.csv','w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

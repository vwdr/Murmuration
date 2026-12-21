"""Decentralized post-survey flight with burst links and pointing dynamics."""
from pathlib import Path
import numpy as np
import torch
from fisher_flight import survey, CUT, L, D, Actor, features, forecast, precision, jacobian, information
from network import Tracker, neighbors, share, scenarios, I
from pointing import advance, pair_gains

ROOT = Path('evidence/network')
CACHE = Path('runs/network')
LEARNERS = (11,22)


class Policy(Actor):
    def __init__(self):
        super().__init__()
        self.edge[0] = torch.nn.Linear(7,16)


def prepare(seeds, radius, rotated, width):
    common = survey(seeds,radius,rotated,width)
    return (*common[:5], *scenarios(seeds))


def fly(batch, mode, actor=None, demos=None, sample=False, pooled=False):
    h,u,w,initial,eps,links,torque = batch
    n = len(h)
    row = np.arange(n)[:,None,None]
    y = h[:, -1]
    model = w.argmax(-1)
    tracker = Tracker(n, pooled=pooled)
    attitude = np.zeros((n,D.N,3,2))
    local, remote = initial.copy(), np.zeros_like(initial)
    isolated, overrides, shared = np.zeros((3,n),int)
    states, commands, logps, reward, gains, angles = [], [], [], [], [], []
    diagnostics, records = [], []
    active = mode in ('collective','bc','nominal','robust')
    for k in range(CUT,D.STEPS):
        obs = y.copy()
        obs[..., :6] += eps[:, k]
        ids, eligible, heard, rel = neighbors(obs, links[:,k])
        p = tracker.update(ids,eligible,heard)
        cmd = np.zeros_like(y[..., :3])
        if k%4==0:
            if active and records:
                extra, number = share(records, ids, heard, model)
                remote += extra
                shared += number.sum(-1)
            records = []
            f = local+remote
            before = precision(f)
            options = L.actions(rel,heard)[...,1:11,:]
            mass = y[...,6]
            remaining = (D.STEPS-k)*D.DT
            joint, _, individual, sd = forecast(rel,heard,mass,options,model,f,
                                                None if mode=='fisher' else p)
            flock = L.utility(rel,heard,options,mass,'flock',remaining)
            if actor is not None or demos is not None:
                x = features(rel,heard,mass,options,remaining,w)
                edge = (individual-individual.mean(-2,keepdims=True))*8
                prob = np.broadcast_to((p.mean(-2)*heard)[...,None,:],edge.shape)
                ext = np.stack([edge.clip(-5,5),prob],-1)
                x = torch.cat([x,torch.from_numpy(ext.astype('float32'))],-1)
            if actor is None:
                choice = (flock+.14*joint).argmax(-1)
            else:
                logits = actor(x)
                if sample:
                    dist = torch.distributions.Categorical(logits=logits/2.5)
                    chosen = dist.sample()
                    logps.append(dist.log_prob(chosen)*torch.from_numpy(heard.any(-1)))
                else:
                    chosen = logits.argmax(-1)
                choice = chosen.numpy()
            cmd = np.take_along_axis(options,choice[...,None,None],-2)[...,0,:]
            blind = ~heard.any(-1)
            isolated += blind.sum(-1)
            cmd[blind] = 0.
            social = np.take_along_axis(flock,choice[...,None],-1)[...,0]
            social[blind] = 0.
            predicted = np.take_along_axis(sd,choice[...,None],-1)[...,0]
            # Post hoc link scoring only. Future states never enter a policy.
            delivered = np.stack([links[:,k+t][row,I,ids] for t in (1,2,3)],-2)
            mask = heard[...,None,:]
            brier = ((p-delivered)**2*mask).sum((1,2,3))
            persist = ((1.-delivered)*mask).sum((1,2,3))
            trials = 3*heard.sum((1,2))
        safe = L.avoid(rel,heard,cmd)
        overrides += (np.linalg.norm(safe-cmd,axis=-1)>1e-8).sum(-1)
        left = np.maximum(0,L.BUDGET-(D.MASS-y[...,6:]))
        safe *= np.minimum(1.,left*D.VE/(D.THRUST*D.DT*D.norm(safe)+1e-25))
        if demos is not None and k%4==0:
            use = ~blind & (np.linalg.norm(safe-cmd,axis=-1)<1e-7)
            demos.append((x[use],torch.from_numpy(choice[use])))
        attitude, volts, angle = advance(attitude,safe,torque[:,k])
        gains.append(pair_gains(volts))
        angles.append(angle)
        y = D.propagate(y,safe)
        if L.SCIENCE[k]:
            quiet = np.linalg.norm(safe,axis=-1)<1e-10
            seen = heard & quiet[...,None] & quiet[row,ids]
            mid = (obs[...,:3]+y[...,:3]+eps[:,k+1,:,:3])/2
            pair = np.where(seen[...,None],mid[...,None,:]-mid[row,ids],0.)
            amp = (volts[...,None,:]*volts[row,ids]).mean(-1)
            local += information(jacobian(pair,model),seen*amp**2)
            records.append((pair,ids,seen,amp))
        if k%4==3:
            after = precision(local+remote)
            reward.append(np.log(after/before)+social)
            diagnostics.append(np.stack([brier,persist,trials,
                abs(predicted-1000/np.sqrt(after)).mean(-1)],-1))
        states.append(y)
        commands.append(safe)
    return dict(h=np.concatenate([h,np.stack(states,1)],1),
                u=np.concatenate([u,np.stack(commands,1)],1),
                gains=np.stack(gains,1),angles=np.stack(angles,1),
                isolated=isolated, overrides=overrides, shared=shared,
                diagnostics=np.stack(diagnostics,1),logps=logps,reward=np.stack(reward))

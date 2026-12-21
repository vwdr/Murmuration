"""Matched nominal and outage policy gradients starting from one shared teacher."""
import numpy as np
import torch
from train_flock import imitate
from adaptive_study import write
from network_flight import Policy, ROOT, prepare, fly, LEARNERS


def clean(batch):
    return (*batch[:5],np.ones_like(batch[5]),batch[6])


def examples(start,n):
    parts = [prepare(range(start+j,start+n,4),r,angle,width)
             for j,(r,angle,width) in enumerate([
                 (.547,False,.85),(.547,True,1.35),(.731,False,1.35),(.731,True,.85)])]
    batch = tuple(np.concatenate(a) for a in zip(*parts))
    demos = []
    for scenario in (clean(batch),batch):
        fly(scenario,'collective',demos=demos)
    return batch, *(torch.cat(a) for a in zip(*demos))


def train(actor, batch, seed, mode, trace):
    torch.manual_seed(100+seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(actor.parameters(),lr=.004)
    for step in range(16):
        sample = rng.choice(len(batch[0]),6,replace=False)
        subset = tuple(a[np.tile(sample,3)] for a in batch)
        if mode=='nominal':
            subset = clean(subset)
        else:
            # Three clean and three burst releases. Match all replicas.
            subset[5][np.arange(18)%6<3] = True
        d = fly(subset,mode,actor=actor,sample=True)
        logp = torch.stack(d['logps'])
        returns = np.cumsum(d['reward'][::-1],axis=0)[::-1].reshape(len(logp),3,6,-1)
        advantage = 1.5*(returns-returns.mean(1,keepdims=True))
        loss = -(logp*torch.tensor(advantage.reshape(logp.shape),dtype=torch.float32)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
        opt.step()
        trace.append(dict(mode=mode,seed=seed,step=step,loss=loss.item(),
                          reward=d['reward'].mean(),coasts=d['isolated'].sum()))


def run():
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    batch,x,y = examples(86000,48)
    _,v,z = examples(87000,16)
    print('Demos and validation',len(y),len(z))
    params,trace = {},[]
    for seed in LEARNERS:
        torch.manual_seed(seed)
        base = Policy()
        imitate(base,x,y)
        for mode in ('bc','nominal','robust'):
            actor = Policy()
            actor.load_state_dict(base.state_dict())
            if mode!='bc':
                train(actor,batch,seed,mode,trace)
            with torch.no_grad():
                print(mode,seed,'validation agreement',(actor(v).argmax(-1)==z).float().mean().item())
                for k,p in actor.state_dict().items():
                    params[f'{mode}{seed}.{k}'] = p.numpy().copy()
    np.savez_compressed(ROOT/'actors.npz',**params)
    write(ROOT/'training.csv',trace)


if __name__=='__main__':
    run()

"""Matched release experiment, with sky truth available only to the reward and evaluator."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from scipy.ndimage import map_coordinates
import dynamics as D
import instrument as I
from adaptive_repeat import draw
from aperture import features, optimize, TEACHER
from planning_images import reconstruct, restored, coords, FLUX_JY
from planning_study import simulate, prepare, write, CUT, observing

ROOT = Path('evidence/aperture')
CACHE = Path('runs/aperture')
TARGETS = ((.707,1.55),(.42,.65))
ORDERS = ('00','01','10','11')
SPLIT = (D.STEPS+CUT)//2
TRAIN = np.arange(94000,94012)
TEST = np.arange(95000,95012)
REPEATS, UPDATES = 3, 12
SEED = 629
LR, BC_LR, BC_STEPS = .04, .08, 80
SHORT_M = 250.
POLICIES = ('radial','coverage','clone','reward','joint')


@lru_cache
def sky(band):
    radius_arcsec,width = TARGETS[band]
    image = I.lens(radius_arcsec*I.ARC,width)
    return restored(image),I.fft(np.pad(image,(I.PAD-1)*I.PIX//2))


def images(states,commands,gains,seed,order):
    """Two disjoint integrations with a fresh inverse problem after retargeting."""
    edges = D.baselines(states)
    midpoint = (edges[1:]+edges[:-1])/2
    phase,noise = draw(0,int(seed))
    quiet = observing(commands[None])[0,CUT:]
    for band,window in zip(order,(slice(0,SPLIT-CUT),slice(SPLIT-CUT,None)),strict=True):
        truth,spectrum = sky(int(band))
        mask = quiet[window]
        mid = midpoint[window][mask]
        samples = np.stack([edges[:-1][window][mask],mid,edges[1:][window][mask]])
        fringe = map_coordinates(spectrum,coords(samples),order=1)
        average = (fringe[0]+4*fringe[1]+fringe[2])/6
        vis = (phase[0,window]*gains[window])[mask]*FLUX_JY*average+noise[0,window][mask]
        recovered = restored(reconstruct(mid[:,:2]/I.WAVE,vis))
        lengths = np.linalg.norm(mid[:,:2],axis=-1)
        yield dict(error=np.linalg.norm(recovered-truth),median_m=np.median(lengths),
                   short_fraction=np.mean(lengths<SHORT_M),samples=len(lengths))


def fly(batch,seeds,orders,policy,weights=None,trace=None):
    bands = np.array([list(order) for order in orders],int)
    rng = np.random.default_rng(SEED)

    def local(k,relative,heard,mass_kg,options,flock):
        cues = features(k,relative,heard,mass_kg,options,flock,bands[:,int(k>=SPLIT)])
        if policy=='demo':
            trace.append(cues)
        if policy=='sample':
            distribution = torch.distributions.Categorical(logits=torch.from_numpy(cues)@weights)
            choice = distribution.sample()
            trace.append(distribution.log_prob(choice).sum(1))
            return choice.numpy()
        return (cues@weights).argmax(-1)

    def joint(k,estimate,options,flock):
        return optimize(k,estimate,options,flock,bands[:,int(k>=SPLIT)],rng)

    paths,commands,gains,_,metrics = simulate(batch,seeds,policy,True,local=local,
                                            joint=joint if policy=='joint' else None)
    scores = [list(images(*flight)) for flight in zip(paths,commands,gains,seeds,orders,strict=True)]
    return scores,metrics,(paths,commands,gains)


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    batch = prepare(TRAIN,.64,False,1.15)
    demos = []
    fly(batch,TRAIN,ORDERS*3,'demo',TEACHER,demos)
    cues = torch.from_numpy(np.concatenate(demos).reshape(-1,10,3))
    labels = (cues@torch.from_numpy(TEACHER)).argmax(-1)
    weights = torch.zeros(3,dtype=torch.float64,requires_grad=True)
    optimizer = torch.optim.Adam([weights],lr=BC_LR)
    for _ in range(BC_STEPS):
        loss = torch.nn.functional.cross_entropy(cues@weights,labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    clone = weights.detach().numpy().copy()
    print('Imitation',clone)
    optimizer = torch.optim.Adam([weights],lr=LR)
    history = []
    for update in range(UPDATES):
        indices = np.repeat((2*update+np.arange(2))%len(TRAIN),REPEATS)
        orders = [ORDERS[(update+j)%4] for j in range(2) for _ in range(REPEATS)]
        trace = []
        scores,_,_ = fly(tuple(field[indices] for field in batch),TRAIN[indices],orders,'sample',weights,trace)
        reward = -torch.tensor([[leg['error'] for leg in flight] for flight in scores])
        # The second image depends on both legs. The first cannot credit future actions.
        returns = torch.stack([reward.sum(1),reward[:,1]],1).reshape(2,REPEATS,2)
        advantage = (returns-returns.mean(1,keepdim=True))*REPEATS/(REPEATS-1)
        log_prob = torch.stack(trace,1).reshape(len(indices),2,-1).sum(-1)
        loss = -(log_prob*advantage.reshape_as(log_prob)).sum(1).mean()
        optimizer.zero_grad()
        loss.backward()
        if not torch.isfinite(weights.grad).all():
            raise ArithmeticError('Nonfinite image reward gradient')
        optimizer.step()
        radial,diversity,flock = weights.detach().numpy()
        history.append(dict(update=update+1,error=float(-reward.mean()),radial=radial,
                            diversity=diversity,flock=flock))
        print(history[-1])
    write(ROOT/'training.csv',history)
    np.savez(ROOT/'weights.npz',clone=clone,reward=weights.detach().numpy())


def evaluate():
    batch = prepare(TEST,.64,False,1.15)
    weights = dict(np.load(ROOT/'weights.npz'),coverage=TEACHER,radial=TEACHER*[1,0,1])
    trials = []
    for policy in POLICIES:
        prefixes = {}
        for order in ORDERS:
            scores,metrics,flight = fly(batch,TEST,[order]*len(TEST),policy,weights.get(policy))
            prefix = flight[0][:,:SPLIT-CUT+1]
            np.testing.assert_array_equal(prefixes.setdefault(order[0],prefix),prefix)
            np.savez(CACHE/f'{policy}-{order}.npz',paths=flight[0],commands=flight[1],gains=flight[2])
            for j,legs in enumerate(scores):
                for leg,score in enumerate(legs):
                    trials.append(dict(policy=policy,order=order,start=TEST[j],leg=leg,**score,
                                       **{key:metrics[key][j] for key in ('gap_m','fuel_g','guards')}))
            print(policy,order,np.mean([legs[1]['error'] for legs in scores]))
    write(ROOT/'trials.csv',trials)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    train()
    evaluate()

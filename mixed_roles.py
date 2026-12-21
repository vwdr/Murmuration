"""Learn one local band choice per telescope from unilateral flight counterfactuals."""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import dynamics as D
import instrument as I
from network import neighbors
from planning_study import simulate,prepare,write,CUT,observing
from aperture import features
from aperture_study import ROOT as APERTURE, SPLIT, TARGETS, sky, coords, draw, FLUX_JY
from planning_images import reconstruct,restored

ROOT = Path('evidence/roles')
CACHE = Path('runs/roles')
TRAIN = np.arange(97000,97032)
TEST = np.arange(98000,98032)
RIDGE = 4.
SHUFFLE_SEED = 391
SCALE_M = 500.
SCALE_M_S = .05
MATCH_JY = .015
SURVEY_ARCSEC, SURVEY_WIDTH = .64, 1.15
DRAW_COUNT = 3


def context(relative,heard):
    """Local, sky-rotation invariant cues at the first post-survey packet."""
    xy = np.where(heard[...,None],relative[...,:2],0.)
    velocity = np.where(heard[...,None],relative[...,3:5],0.)
    length = np.linalg.norm(xy,axis=-1)
    count = heard.sum(-1)
    divisor = np.maximum(count,1)
    mean = length.sum(-1)/divisor
    spread = np.sqrt((((length-mean[...,None])**2)*heard).sum(-1)/divisor)
    radial = (velocity*xy).sum(-1)/np.maximum(length,1.)
    shortest = np.where(heard,length,np.inf).min(-1)
    return np.stack([count/D.K,mean/SCALE_M,spread/SCALE_M,
                     np.where(count,shortest,0.)/SCALE_M,
                     radial.sum(-1)/divisor/SCALE_M_S,
                     np.linalg.norm(xy.sum(-2),axis=-1)/divisor/SCALE_M],-1)


def initial_cues(batch):
    survey,_,_,_,nav,links,_ = batch
    estimate = survey[:,-1].copy()
    estimate[...,:6] += nav[:,CUT]
    _,_,heard,relative = neighbors(estimate,links[:,CUT])
    return context(relative,heard)


def flight(batch,seeds,roles):
    weights = np.load(APERTURE/'weights.npz')['reward']

    def steer(k,relative,heard,mass_kg,options,flock):
        inputs = k,relative,heard,mass_kg,options,flock
        scores = [features(*inputs,cue)@weights for cue in range(2)]
        return np.where(roles[...,None],scores[1],scores[0]).argmax(-1)

    paths,commands,gains,_,metrics = simulate(batch,seeds,'roles',True,local=steer)
    return paths,commands,gains,metrics


def measure(path,commands,gains,seed,target,draws,match=False,first_draw=0):
    """Second-leg morphology error at native flux or fixed noiseless RMS visibility."""
    edges = D.baselines(path[SPLIT-CUT:])
    mask = observing(commands[None])[0,SPLIT:]
    left,right = edges[:-1][mask],edges[1:][mask]
    mid = (left+right)/2
    truth,spectrum = sky(target)
    fringe = map_coordinates(spectrum,coords(np.stack([left,mid,right])),order=1)
    signal = FLUX_JY*gains[SPLIT-CUT:][mask]*(fringe[0]+4*fringe[1]+fringe[2])/6
    rms_jy = np.sqrt(np.mean(abs(signal)**2))
    if not np.isfinite(rms_jy) or rms_jy<=0:
        raise ArithmeticError('Missing correlated flux')
    phase,noise = draw(0,int(seed))
    errors = []
    for index in range(first_draw,first_draw+draws):
        gain = MATCH_JY/rms_jy if match else 1.
        vis = gain*signal*phase[index,SPLIT-CUT:][mask]+noise[index,SPLIT-CUT:][mask]
        image = restored(reconstruct(mid[:,:2]/I.WAVE,vis))
        errors.append(np.linalg.norm(image-truth))
    return np.mean(errors),rms_jy,len(mid)


def fit(cues,advantages):
    """Ridge estimate of the per-vehicle change in reward from selecting long."""
    center = cues.mean((0,1))
    scale = cues.std((0,1))
    if (scale<=0).any():
        raise ValueError('Unidentified role predictor')
    design = ((cues-center)/scale).reshape(-1,len(center))
    response = advantages.reshape(len(design),-1)
    bias = response.mean(0)
    slopes = np.linalg.solve(design.T@design+RIDGE*np.eye(len(center)),design.T@(response-bias))
    return center,scale,bias,slopes


def train():
    batch = prepare(TRAIN,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    cues = initial_cues(batch)
    errors = np.empty((D.N+1,len(TRAIN),len(TARGETS)))
    for case in range(D.N+1):
        roles = np.broadcast_to(np.arange(D.N)==case-1,cues.shape[:2])
        paths,commands,gains,_ = flight(batch,TRAIN,roles)
        for j,seed in enumerate(TRAIN):
            for target in range(len(TARGETS)):
                errors[case,j,target] = measure(paths[j],commands[j],gains[j],seed,target,1)[0]
        print('Long vehicle',case-1,'mean error',errors[case].mean(0))
    advantages = errors[0,:,None,:]-errors[1:].transpose(1,0,2)
    center,scale,bias,slopes = fit(cues,advantages)
    np.savez(ROOT/'credit.npz',center=center,scale=scale,bias=bias,slopes=slopes,
             starts=TRAIN,cues=cues,errors=errors)
    print('Mean unilateral advantage',bias,'positive fraction',(advantages>0).mean((0,1)))


def evaluate():
    batch = prepare(TEST,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    with np.load(ROOT/'credit.npz') as model:
        predicted = (initial_cues(batch)-model['center'])/model['scale']@model['slopes']+model['bias']
    trials = []
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffle = rng.random(predicted.shape[:2]).argsort(1)
    for target in range(len(TARGETS)):
        local = predicted[...,target]>0
        print('Target',target,'long roles per release',local.sum(1))
        policies = dict(short=np.zeros_like(local),long=np.ones_like(local),local=local,
                        shuffled=np.take_along_axis(local,shuffle,1),split=shuffle<D.N//2)
        for policy,roles in policies.items():
            paths,commands,gains,metrics = flight(batch,TEST,roles)
            np.savez(CACHE/f'{target}-{policy}.npz',paths=paths,commands=commands,gains=gains,roles=roles)
            for j,seed in enumerate(TEST):
                args = paths[j],commands[j],gains[j],seed,target,DRAW_COUNT
                error,rms_jy,count = measure(*args)
                matched = measure(*args,match=True)[0]
                trials.append(dict(target=target,policy=policy,start=seed,n_long=roles[j].sum(),
                                   error=error,matched=matched,rms_mjy=1000*rms_jy,samples=count,
                                   gap_m=metrics['gap_m'][j],fuel_g=metrics['fuel_g'][j],
                                   guards=metrics['guards'][j]))
            print(policy,np.mean([row['error'] for row in trials[-len(TEST):]]))
    write(ROOT/'trials.csv',trials)


if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    train()
    evaluate()

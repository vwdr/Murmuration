"""Thermal-noise-weighted local power contrasts across physical interferometer pairs."""
from pathlib import Path
import numpy as np
import dynamics as D
import instrument as I
from adaptive import CUT,measurements,packets
from visibility_credit import (TRAIN,TARGETS,LABELS,MIN_PACKETS,survey_batch,initial_cues,
                               summarize,predicted_gains,fit,predict,neighbors,elect)

ROOT = Path('evidence/pairs')
CACHE = Path('runs/pairs')
SHUFFLE_SEED = 386
MIN_LENGTH_M = 1e-9
MIN_EXPOSURES = 2
SCALE_WAVELENGTHS = 4e5


def permute_power(power,valid,seeds):
    """Rotate only the valid measurements at one receiver and one epoch."""
    scrambled = power.copy()
    for j,seed in enumerate(seeds):
        rng = np.random.default_rng([seed,SHUFFLE_SEED])
        for vehicle,k in zip(*np.nonzero(valid[j].sum(-1)>1),strict=True):
            mask = valid[j,vehicle,k]
            shift = rng.integers(1,mask.sum())
            scrambled[j,vehicle,k,mask] = np.roll(power[j,vehicle,k,mask],shift)
    return scrambled


def contrasts(baseline_m,power_jy2,pair_id):
    """Relate pair mean power to radius and axial orientation in the Fourier plane."""
    valid = pair_id>=0
    uv = baseline_m[...,:2]/I.WAVE
    radius = np.linalg.norm(uv,axis=-1)
    x,y = np.moveaxis(uv/np.maximum(radius[...,None],MIN_LENGTH_M/I.WAVE),-1,0)
    modes = np.stack([radius/SCALE_WAVELENGTHS,x*x-y*y,2*x*y],-1)
    # Membership follows physical pair IDs as nearest-neighbor ranks change.
    member = (pair_id[...,None]==np.arange(len(D.I)))
    counts = member.sum((-3,-2))
    n = np.maximum(counts,1)
    mean = np.einsum('...tkp,...tk->...p',member,np.where(valid,power_jy2,0.))/n
    basis = np.einsum('...tkp,...tkd->...pd',member,modes)/n[...,None]
    # Var(|V+n|²) = 4 sigma² (|V|² + sigma²) for equal quadrature variances.
    # Use a nonnegative plug-in only for variance. The signed power mean is retained.
    variance = 4*I.SIGMA**2*(np.maximum(mean,0.)+I.SIGMA**2)/n
    weights = np.where(counts>=MIN_EXPOSURES,1/variance,0.)
    total = weights.sum(-1,keepdims=True)
    weights /= np.where(total>0,total,1.)
    centered = mean-(weights*mean).sum(-1,keepdims=True)
    return ((weights*centered)[...,None]*basis).sum(-2)


def local_features(batch,seeds,target,noise_seeds=None):
    survey,commands = batch[:2]
    vis = measurements(survey,seeds if noise_seeds is None else noise_seeds,*TARGETS[target])
    baseline,local,valid,ids = packets(survey,commands,seeds,vis,with_pairs=True)
    summary,count = summarize(baseline,local,valid)
    pooled = np.concatenate([initial_cues(batch),summary],-1)
    power = abs(local)**2-2*I.SIGMA**2
    aligned = contrasts(baseline,power,ids)
    scrambled = contrasts(baseline,permute_power(power,valid,seeds),ids)
    return pooled,aligned,scrambled,count


def train():
    ROOT.mkdir(exist_ok=True,parents=True)
    with np.load(LABELS/'training.npz') as labels:
        np.testing.assert_array_equal(labels['starts'],TRAIN)
        gain = labels['gain'].mean(-1)
    for target in range(len(TARGETS)):
        batch = survey_batch(TRAIN,target)
        pooled,aligned,_,_ = local_features(batch,TRAIN,target)
        center,scale,bias,slopes = fit(np.concatenate([pooled,aligned],-1),gain[...,target:target+1])
        print('Target',target,'pair coefficients',slopes[-3:,0])
        np.savez(ROOT/f'model-{target}.npz',center=center,scale=scale,bias=bias,slopes=slopes)


def assign(batch,seeds,target,noise_seeds=None,*,augmented=False):
    pooled,aligned,scrambled,count = local_features(batch,seeds,target,noise_seeds)
    forecast = predicted_gains({'signal':pooled},target)
    with np.load(ROOT/f'model-{target}.npz') as model:
        coefficients = tuple(model[k] for k in ('center','scale','bias','slopes'))
        for name,cues in [('aligned',aligned),('scrambled',scrambled)]:
            forecast[name] = predict(np.concatenate([pooled,cues],-1),coefficients)[...,0]
    if augmented:
        with np.load(ROOT/f'augmented-{target}.npz') as model:
            coefficients = tuple(model[k] for k in ('center','scale','bias','slopes'))
            forecast['augmented'] = predict(np.concatenate([pooled,aligned],-1),coefficients)[...,0]
    survey,_,_,_,nav,links,_ = batch
    estimate = survey[:,-1].copy()
    estimate[...,:6] += nav[:,CUT]
    ids,_,heard,_ = neighbors(estimate,links[:,CUT])
    roles = {'short':np.zeros_like(count,bool)}
    for name,credit in forecast.items():
        roles[name] = elect(np.where(heard.any(-1)&(count>=MIN_PACKETS),credit,0.),ids,heard)
    return roles


if __name__=='__main__':
    train()

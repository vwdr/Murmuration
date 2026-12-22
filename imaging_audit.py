"""Freeze flown baselines before crossing Fourier coverage with instrument errors."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.ndimage import map_coordinates
import dynamics as D
import instrument as I
from aperture_study import CUT,SPLIT,TARGETS,sky,draw,coords,observing,FLUX_JY,write
from mixed_roles import prepare,flight,SURVEY_ARCSEC,SURVEY_WIDTH,measure
from planning_images import reconstruct,restored

ROOT = Path('evidence/imaging')
CACHE = Path('runs/imaging')
PILOT = np.arange(112000,112008)
HELD = np.arange(113000,113024)
LAYOUTS = ('flown','angle','radius','both')
CONDITIONS = ('clean','phase','thermal','full')
COVERAGE_SEED = 501
DRAWS = 3
REPLAY_TOL = 1e-9


def freeze(starts,policies):
    """Store the exact state, executed commands and voltages used by every replay."""
    CACHE.mkdir(parents=True,exist_ok=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    batch = prepare(starts,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    manifest = []
    for policy in policies:
        roles = np.full((len(starts),D.N),policy=='long')
        paths,commands,gains,_ = flight(batch,starts,roles)
        for seed,path,cmd,gain in zip(starts,paths,commands,gains,strict=True):
            digest = hashlib.sha256(path.tobytes()+cmd.tobytes()+gain.tobytes()).hexdigest()
            np.savez(CACHE/f'{seed}-{policy}.npz',path=path,commands=cmd,gains=gain)
            manifest.append(dict(start=seed,policy=policy,sha256=digest))
    write(ROOT/f'paths-{starts[0]}.csv',manifest)


def frozen(seed,policy):
    with np.load(CACHE/f'{seed}-{policy}.npz') as archive:
        return tuple(archive[k] for k in ('path','commands','gains'))


def exposures(path,commands,gains,seed):
    """Return three projected locations per quiet integration, plus paired disturbances."""
    mask = observing(commands[None])[0,SPLIT:]
    edges = D.baselines(path[SPLIT-CUT:])[...,:2]
    left,right = edges[:-1][mask],edges[1:][mask]
    phase,noise = draw(0,int(seed))
    return (np.stack([left,(left+right)/2,right]),gains[SPLIT-CUT:][mask],
            phase[:,SPLIT-CUT:][:,mask],noise[:,SPLIT-CUT:][:,mask])


def coverage(samples_m,layout,seed):
    """Synthetic midpoints retain the original within-exposure displacements in meters."""
    if layout not in LAYOUTS:
        raise ValueError(layout)
    if layout=='flown':
        return samples_m
    mid = samples_m[1]
    radius = np.linalg.norm(mid,axis=-1)
    angle = np.arctan2(mid[:,1],mid[:,0])
    bins = (np.arange(len(mid))+.5)/len(mid)
    rng = np.random.default_rng([seed,COVERAGE_SEED])
    angles = rng.permutation(bins)*np.pi
    radii = rng.permutation(bins)*radius.max()
    if layout in ('angle','both'):
        angle = angles
    if layout in ('radius','both'):
        radius = radii
    replacement = radius[:,None]*np.stack([np.cos(angle),np.sin(angle)],-1)
    return (samples_m-mid)+replacement


def source(samples_m,target):
    """Motion-averaged intrinsic visibility in Jy from the reference sky FFT."""
    fringe = map_coordinates(sky(target)[1],coords(samples_m),order=1)
    return FLUX_JY*(fringe[0]+4*fringe[1]+fringe[2])/6


def score(image_jy,target):
    return np.linalg.norm(restored(image_jy)-sky(target)[0])


def observations(signal,gain,phase,noise):
    """Keep pointing gain in every factorial cell. The ideal cell also removes it."""
    yield 'ideal',signal[None]
    attenuated = gain*signal
    yield 'clean',attenuated[None]
    yield 'phase',attenuated*phase[:DRAWS]
    yield 'thermal',attenuated+noise[:DRAWS]
    yield 'full',attenuated*phase[:DRAWS]+noise[:DRAWS]


def run(starts,policies,name):
    rows = []
    for policy in policies:
        for seed in starts:
            trajectory = frozen(seed,policy)
            samples,gain,phase,noise = exposures(*trajectory,seed)
            for layout in LAYOUTS:
                baseline = coverage(samples,layout,seed)
                lengths = np.linalg.norm(baseline[1],axis=-1)
                for target in range(len(TARGETS)):
                    signal = source(baseline,target)
                    row = dict(start=seed,policy=policy,target=target,layout=layout,
                               samples=len(signal),min_m=lengths.min(),max_m=lengths.max(),
                               rms_mjy=1000*np.sqrt(np.mean(abs(signal)**2)))
                    for condition,vis in observations(signal,gain,phase,noise):
                        row[condition] = np.mean([score(reconstruct(baseline[1]/I.WAVE,v),target) for v in vis])
                    if layout=='flown':
                        reference = measure(*trajectory,seed,target,DRAWS)[0]
                        np.testing.assert_allclose(row['full'],reference,atol=REPLAY_TOL,rtol=0)
                    rows.append(row)
            print(policy,seed,'complete')
    write(ROOT/f'{name}.csv',rows)
    for layout in LAYOUTS:
        subset = [r for r in rows if r['layout']==layout]
        print(layout,{k:round(float(np.mean([r[k] for r in subset])),5)
                      for k in ('ideal',*CONDITIONS,'rms_mjy')})


if __name__=='__main__':
    freeze(PILOT,['short'])
    run(PILOT,['short'],'pilot')

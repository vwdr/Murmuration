"""Reconstruct the worst fleet loss and replay its one-hop decision game."""
import numpy as np
import instrument as I
import dynamics as D
from network import scenarios
from imaging_audit import CUT, SPLIT, observing, exposures, REPLAY_TOL
from imaging_solver import operator
from inverse_bench import PHOT_SIGMA_JY, fit
from inverse_flights import track
from reliability import TARGETS, FLUX_JY, station_errors, sky
from reliability_maps import smooth
from utility_eval import signal, propagate, profiles
from utility_local import packets, tables
from utility_report import records
from utility_releases import ROOT, CACHE
from planning_movie import replay
from planning_images import restored

LIMIT = .21
METHODS = ('coast','full','fuel')
LABELS = ('Truth','Coast + guard','Local utility','No overlap penalty')
MSE_TOL_UJY2 = 1e-6


def case(seed,layout,target):
    path,cmd,gains = track(seed,layout)
    packet = packets(seed,layout)
    past = len(packet[0])
    mask = observing(cmd[None])[0,SPLIT:]
    rng = np.random.default_rng([seed,1071])
    voltage = station_errors(rng.normal(size=(len(mask),D.N,2)),True)
    noise = I.SIGMA*(rng.normal(size=mask.shape)+1j*rng.normal(size=mask.shape))
    phot = rng.normal(FLUX_JY,PHOT_SIGMA_JY,len(TARGETS))[TARGETS.index(target)]
    samples,gain,_,_ = exposures(path,cmd,gains,seed)
    history = signal(samples[:,:past],gain[:past],sky(target))*voltage[mask][:past]+noise[mask][:past]
    return tables(packet,history,phot),phot,voltage,noise


def render():
    results = records('scores')
    worst = min((r for r in results if r['policy']=='full'),key=lambda r:float(r['gain_ujy2']))
    seed,layout,target = int(worst['seed']),worst['layout'],worst['target']
    game,phot,voltage,noise = case(seed,layout,target)
    proposed,_ = profiles(*game,seed)
    paths,burns,beams,_,_ = propagate(*track(seed,layout),np.stack([proposed[k] for k in METHODS]),
                                      scenarios([seed])[1],seed)
    truth = sky(target)
    counts,spectra,maps = [],[],[]

    def reconstruct(uv,vis):
        return fit(operator(uv),vis,I.SIGMA,phot,None)

    for name,path,cmd,gains in zip(METHODS,paths,burns,beams,strict=True):
        mask = observing(cmd[None])[0,SPLIT:]
        samples,gain,_,_ = exposures(path,cmd,gains,seed)
        uv = samples[1]/I.WAVE
        vis = signal(samples,gain,truth)*voltage[mask]+noise[mask]
        counts.append(np.r_[np.zeros(SPLIT-CUT,int),mask.sum(1).cumsum()])
        spectra.append((uv,vis))
        image = reconstruct(uv,vis)
        mse = 1e12*np.mean(smooth(image-truth)**2)
        saved = next(r for r in results if int(r['seed'])==seed and r['target']==target
                     and r['layout']==layout and r['policy']==name)
        np.testing.assert_allclose(mse,float(saved['mse_ujy2']),rtol=0,atol=MSE_TOL_UJY2)
        print(seed,target,name,'samples',len(uv),'MSE',mse)
        maps.append(restored(image))
        for end in np.unique(counts[-1])[1:]:
            assert restored(reconstruct(uv[:end],vis[:end])).max()<LIMIT
    assert restored(truth).max()<LIMIT

    def verify(index,image):
        np.testing.assert_allclose(image,maps[index],rtol=0,atol=REPLAY_TOL)

    replay(paths,paths[...,7:11],np.stack(counts),spectra,restored(truth),verify,LABELS,seed,
           'Local utility',CACHE/'Murmuration-Utility.mp4',ROOT/'Utility',
           reconstructors=(reconstruct,)*3,limit=LIMIT,sample_label="local utility pairs")


if __name__=='__main__':
    render()

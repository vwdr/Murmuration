"""Separate loss of correlated flux from station noise and inverse imaging."""
import numpy as np
from scipy.ndimage import map_coordinates
from aperture_study import ROOT,CACHE,TARGETS,SPLIT,CUT,observing,sky,coords,FLUX_JY,write,D,I
from aperture_choice import CONFIRM
from aperture_audit import paired


def run():
    trials = []
    for cue in range(2):
        with np.load(CACHE/f'choice-{cue}.npz') as flight:
            edges = D.baselines(flight['paths'][:,SPLIT-CUT:])
            mid = (edges[:,1:]+edges[:,:-1])/2
            mask = observing(flight['commands'])[:,SPLIT:]
            gains = flight['gains'][:,SPLIT-CUT:]
        samples = coords(np.stack([edges[:,:-1],mid,edges[:,1:]]))
        for target in range(len(TARGETS)):
            fringe = map_coordinates(sky(target)[1],samples,order=1)
            signal_jy = FLUX_JY*gains*(fringe[0]+4*fringe[1]+fringe[2])/6
            for j,seed in enumerate(CONFIRM):
                rms_jy = np.sqrt(np.mean(abs(signal_jy[j][mask[j]])**2))
                trials.append(dict(cue=cue,target=target,start=seed,rms_mjy=1000*rms_jy,
                                   rms_over_noise=rms_jy/(np.sqrt(2)*I.SIGMA)))
    write(ROOT/'signal.csv',trials)
    for target in range(len(TARGETS)):
        short,long = np.array([row['rms_mjy'] for row in trials if row['target']==target]).reshape(2,-1)
        print(target,short.mean(),long.mean(),paired('short minus long mJy',short-long))


if __name__=='__main__':
    run()

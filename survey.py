"""Controlled reward ablation starting from each fixed imitation checkpoint."""
import torch
import numpy as np
import instrument as inst
import dynamics as D
from learn import load, improve, save


class Coverage:
    """Count independent, newly visited uv cells per step. Conjugates count once."""
    def __init__(self, size):
        self.seen = np.zeros((size,inst.PIX,inst.PIX),bool)

    def __call__(self, y, z):
        xy = (D.baselines(y)+D.baselines(z))[...,:2]*inst.FIELD/(2*inst.WAVE)
        xy = np.rint(xy).astype(int)
        x,y = xy.transpose(2,0,1)
        sign = np.where((x<0)|((x==0)&(y<0)),-1,1)
        if np.abs(xy).max()>=inst.PIX//2:
            raise ValueError("Array exceeds sampled field")
        old = self.seen.sum((1,2))
        self.seen[np.arange(len(x))[:,None], x*sign, y*sign] = True
        return (self.seen.sum((1,2))-old)/len(D.I)


if __name__=='__main__':
    for seed in (11,22,33):
        print('Survey seed',seed,flush=True)
        actor = load('bc'+str(seed))
        torch.manual_seed(100+seed)
        improve(actor,seed,30,bonus=Coverage)
        save(actor,'survey'+str(seed))

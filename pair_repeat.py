"""Apply survey noise augmentation while keeping the same 32 training geometries."""
import numpy as np
from mixed_roles import RIDGE
from pair_credit import ROOT,TRAIN,LABELS,TARGETS,survey_batch,local_features
from pair_study import run

STARTS = np.arange(111000,111096)
NOISE_COPIES = 8
TRAIN_STRIDE = 30000


def augmented_fit(cues,reward):
    """Keep total weight per vehicle fixed when adding synthetic survey draws."""
    center = cues.mean((0,1,2))
    scale = cues.std((0,1,2))
    if (scale<=0).any():
        raise ArithmeticError('Unidentified credit feature')
    design = ((cues-center)/scale).reshape(-1,len(center))
    response = np.broadcast_to(reward,cues.shape[:-1]).reshape(-1,1)
    bias = response.mean(0)
    slopes = np.linalg.solve(design.T@design+len(cues)*RIDGE*np.eye(len(center)),design.T@(response-bias))
    return center,scale,bias,slopes


def train(target):
    batch = survey_batch(TRAIN,target)
    draws = []
    for k in range(NOISE_COPIES):
        pooled,aligned,_,_ = local_features(batch,TRAIN,target,TRAIN+k*TRAIN_STRIDE)
        draws.append(np.concatenate([pooled,aligned],-1))
    with np.load(LABELS/'training.npz') as archive:
        np.testing.assert_array_equal(archive['starts'],TRAIN)
        gain = archive['gain'][:,:,target].mean(-1)
    center,scale,bias,slopes = augmented_fit(np.stack(draws),gain)
    np.savez(ROOT/f'augmented-{target}.npz',center=center,scale=scale,bias=bias,slopes=slopes)


if __name__=='__main__':
    for target in range(len(TARGETS)):
        train(target)
    run(STARTS,augmented=True)

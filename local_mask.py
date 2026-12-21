"""Check the result after enforcing identical baseline availability."""
import numpy as np
import local_repeat
from local_stats import OUT,load,paired


if __name__=='__main__':
    modes = ['fixed_flock','fixed_ensemble']
    masks = []
    for mode in modes:
        with np.load(OUT/f'confirm-{mode}.npz') as f:
            masks.append(f['mask'])
            print(mode,'lost',1680*128-f['mask'].sum())
    common = masks[0]&masks[1]
    print('differing pair slots',np.sum(masks[0]!=masks[1]))
    for mode in modes:
        with np.load(OUT/f'confirm-{mode}.npz') as f:
            np.savez(OUT/f'common-{mode}.npz',h=f['h'],mask=common)
    local_repeat.run('common',range(71000,71128),modes,1.,'common')
    print(paired(load('common'),'mae_mas',modes[1],modes[0]))

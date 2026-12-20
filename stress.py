"""Match grid spacing for the wide-source stress test."""
from radius import infer, RADII, PATH_UM
from round2 import MODELS, STARTS, OUT, write
import numpy as np


if __name__=='__main__':
    rows = []
    for model in MODELS:
        h = np.load(OUT/(model+'.npz'))['y']
        wide,flag = infer(h,STARTS,grid=np.linspace(.4,.9,501),width_scale=1.1)
        print(model,'wide fine-grid MAE',1000*np.mean(abs(wide-RADII[:,None,None]),axis=(0,2)))
        for (j,k,i),a in np.ndenumerate(wide):
            rows.append(dict(model=model,seed=STARTS[i],radius_as=RADII[j],path_um=PATH_UM[k],
                             wide_error_mas=(a-RADII[j])*1000,flagged=int(flag[j,k,i])))
    write('stress.csv',rows)

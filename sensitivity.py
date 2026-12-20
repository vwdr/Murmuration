"""Repeat the radius fits with finer search and a mismatched source width."""
import numpy as np
from radius import infer,RADII,PATH_UM
from round2 import MODELS,STARTS,OUT,write


def check():
    rows = []
    base = np.genfromtxt(OUT/'radius.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    for model in MODELS:
        h = np.load(OUT/(model+'.npz'))['y']
        original = base[base['model']==model]['estimate_as'].reshape(3,2,len(STARTS))
        fine,bad = infer(h,STARTS,grid=np.linspace(.4,.9,501))
        wide,flag = infer(h,STARTS,width_scale=1.1)
        print(model,'median / max shift (mas)',np.median(abs(fine-original))*1000,
              np.max(abs(fine-original))*1000,'flags',bad.sum()+flag.sum(),
              'wide source MAE',1000*np.mean(abs(wide-RADII[:,None,None]),axis=(0,2)))
        for (j,k,i),a in np.ndenumerate(fine):
            rows.append(dict(model=model,seed=STARTS[i],radius_as=RADII[j],path_um=PATH_UM[k],
                             fine_error_mas=(a-RADII[j])*1000,
                             grid_shift_mas=(a-original[j,k,i])*1000,
                             wide_error_mas=(wide[j,k,i]-RADII[j])*1000,
                             flagged=int(bad[j,k,i] or flag[j,k,i])))
    write('sensitivity.csv',rows)


if __name__=='__main__':
    check()

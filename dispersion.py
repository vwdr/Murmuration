"""Paired open-loop sensitivity of the S1 trim to initial velocity error."""
import csv
import numpy as np
from stari import OUT, start, trim, coast, path


def trial(sigma,draws,initial):
    # sigma is per-axis mm/s. Apply the identical error to both options.
    y = np.repeat(initial[None],len(draws),axis=0)
    y[:,:,1,3:6] += draws[:,None,:]*sigma/1000
    s = path(coast(y)[721:])
    return np.sqrt(np.mean(s*s,axis=0))


def study():
    OUT.mkdir(exist_ok=True,parents=True)
    y = start([100.])
    fixed,_ = trim(y)
    options = np.concatenate((y,fixed))
    draws = np.random.default_rng(63000).normal(size=(128,3))
    with (OUT/'dispersion.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['sigma_mm_s','trial','vx_mm_s','vy_mm_s','vz_mm_s','free_rms_m','trim_rms_m'])
        for sigma in [.001,.01,.03,.1]:
            rms = trial(sigma,draws,options)
            diff = rms[:,1]-rms[:,0]
            j = int(diff.argmax())
            print(sigma,'wins',sum(diff<0),'median RMS',np.median(rms,axis=0),
                  'worst trim-minus-free',diff[j],'trial',j)
            for i,pair in enumerate(rms):
                w.writerow([sigma,i,*(draws[i]*sigma),*pair])


if __name__=='__main__':
    study()

"""Bootstrap independent releases with sky and noise replication kept paired."""
import csv
import numpy as np
from planning_study import STARTS, RADII_ARCSEC, POLICIES, ROOT, write

BOOTSTRAP_SEED = 91880
RESAMPLES = 20000


def report():
    with open(ROOT/'trials.csv') as stream:
        flights = list(csv.DictReader(stream))
    with open(ROOT/'images.csv') as stream:
        images = list(csv.DictReader(stream))
    expected = [(r,a,b,m,s) for r in RADII_ARCSEC for a in (0,90) for b in (0,1)
                for m in POLICIES for s in STARTS]
    for rows in (flights,images):
        keys = [(float(f['radius_arcsec']),int(f['angle_deg']),int(f['burst']),
                 f['policy'],int(f['start'])) for f in rows]
        if keys!=expected:
            raise ValueError('Mismatched release order')
    def measure(key):
        rows = images if key in images[0] else flights
        return np.array([float(f[key]) for f in rows]).reshape(4,2,3,len(STARTS))
    resampled = np.random.default_rng(BOOTSTRAP_SEED).integers(len(STARTS),size=(RESAMPLES,len(STARTS)))
    print('Min gap m, pairs, guards',measure('gap_m').min(),measure('pairs').min(),measure('guards').sum())
    print('Recovery seconds and counts',np.unique(measure('recovery_sec')[:,1],return_counts=True))
    print('Matched fuel max difference g',np.ptp(measure('fuel_g'),axis=2).max())
    contrasts = []
    for case,condition in enumerate(('clean','burst')):
        for metric in ('mae_mas','image_error','dirty_error','fleet_sd_mas','local_sd_mas','fuel_g','objective_gain'):
            means = measure(metric)[:,case].mean(0)
            print(condition,metric,means.mean(-1))
            for policy,reference in [(1,0),(2,0),(1,2)]:
                delta = means[policy]-means[reference]
                lo,hi = np.quantile(delta[resampled].mean(1),[.025,.975])
                contrasts.append(dict(condition=condition,metric=metric,policy=POLICIES[policy],
                                      reference=POLICIES[reference],mean=means[policy].mean(),
                                      reference_mean=means[reference].mean(),change=delta.mean(),
                                      lower=lo,upper=hi,negative=(delta<0).sum(),
                                      largest_increase_start=STARTS[delta.argmax()]))
                if metric in ('mae_mas','image_error'):
                    print(POLICIES[policy],POLICIES[reference],delta.mean(),lo,hi,
                          (delta<0).sum(),STARTS[delta.argmax()])
    write(ROOT/'contrasts.csv',contrasts)


if __name__=='__main__':
    report()

"""Independent RHS and DOP853 replay, with discontinuities at command boundaries."""
import csv
import numpy as np
from scipy.integrate import solve_ivp
from network_study import CACHE,ROOT,SKIES,POLICIES,write
import dynamics as D


def rhs(t, flat, force):
    y = flat.reshape(-1,7)
    r = y[:,:3]
    r2 = np.sum(r*r,axis=1,keepdims=True)
    correction = r*(5*r[:,2:]**2/r2-1)
    correction[:,2] -= 2*r[:,2]
    accel = D.MU*(-r + 1.5*D.J2*D.RE**2*correction/r2)/r2**1.5
    flow = -np.sqrt(np.sum(force**2,axis=1,keepdims=True))/D.VE
    return np.column_stack((y[:,3:6],accel+force/y[:,6:],flow)).ravel()


def independent(initial,u):
    result = [initial]
    for cmd in u.swapaxes(0,1):
        force = D.THRUST*cmd.reshape(-1,3)
        if np.linalg.norm(force,axis=-1).max()>D.THRUST+1e-12:
            raise ValueError('Unmodeled saturation')
        z = solve_ivp(rhs,(0,D.DT),result[-1].ravel(),args=(force,),method='DOP853',
                      first_step=D.DT,max_step=D.DT,rtol=2e-13,atol=1e-12)
        if not z.success:
            raise RuntimeError(z.message)
        result.append(z.y[:,-1].reshape(initial.shape))
    return np.stack(result,1)


def run():
    with open(CACHE/'audit.csv') as f:
        rows = list(csv.DictReader(f))
    checks = []
    for r in SKIES:
        subset = [row for row in rows if float(row['radius'])==r]
        picks = []
        for key in POLICIES:
            for case in ('clean','burst'):
                picks.append(min((i for i,a in enumerate(subset) if a['case']==case and
                                  (a['mode'],int(a['seed']))==key),key=lambda i:float(subset[i]['gap_m'])))
        with np.load(CACHE/f'{r}.npz') as f:
            h,u = f['h'][picks],f['u'][picks]
        delta = independent(h[:,0],u)-h
        for j,pick in enumerate(picks):
            meta = {k:subset[pick][k] for k in ('radius','angle','case','mode','seed','start')}
            checks.append(dict(**meta,position_m=np.linalg.norm(delta[j,...,:3],axis=-1).max(),
                               baseline_m=np.linalg.norm(D.baselines(delta[j]),axis=-1).max(),
                               speed_m_s=np.linalg.norm(delta[j,...,3:6],axis=-1).max(),
                               mass_kg=abs(delta[j,...,6]).max()))
    write(ROOT/'orbit.csv',checks)
    for key in ('position_m','baseline_m','speed_m_s','mass_kg'):
        print(len(checks),key,max(a[key] for a in checks))


if __name__=='__main__':
    run()

"""Two-spacecraft orbital geometry benchmark. SI. No payload or attitude model."""
from pathlib import Path
import csv
import numpy as np
from scipy.integrate import solve_ivp
import dynamics as D

OUT = Path('runs/stari')
A = 6878000.
INC = np.deg2rad(97.402)
PERIOD = 2*np.pi*np.sqrt(A**3/D.MU)
LENGTHS = np.array([100.,70.,50.,30.,10.])
T = np.array([0.,np.cos(INC),np.sin(INC)])
N = np.array([0.,-np.sin(INC),np.cos(INC)])
STAR = (T+N)/np.sqrt(2.)


def circular(node,u):
    p = np.array([np.cos(node),np.sin(node),0.])
    q = np.array([-np.sin(node)*np.cos(INC),np.cos(node)*np.cos(INC),np.sin(INC)])
    return np.r_[A*(np.cos(u)*p+np.sin(u)*q),
                 np.sqrt(D.MU/A)*(-np.sin(u)*p+np.cos(u)*q),D.MASS]


def start(lengths=LENGTHS):
    # Quasi-nonsingular ROEs (Rizza et al., Eq. 9, Table 3).
    # Chief u=Omega=0. delta lambda = delta i_y = L/a.
    def pair(length):
        node = length/(A*np.sin(INC))
        return [circular(0,0),circular(node,length/A-node*np.cos(INC))]
    return np.array([pair(x) for x in lengths])


def path(y):
    return (y[...,1,:3]-y[...,0,:3])@STAR


def coast(y,orbits=5,samples=720,j2=D.J2):
    h = [y]
    zero = np.zeros_like(y[...,:3])
    for _ in range(orbits*samples):
        h.append(D.propagate(h[-1],zero,PERIOD/samples,j2))
    return np.stack(h)


def trim(y):
    """One forward-difference sensitivity solve over orbit 1, inertial m/s."""
    eps = 1e-5
    trials = np.repeat(y[:,None],4,axis=1)
    trials[:,1:,1,3:6] += eps*np.eye(3)
    s = path(coast(trials,1))
    J = (s[:,:,1:]-s[:,:,:1])/eps
    dv = np.stack([np.linalg.lstsq(J[:,i],-s[:,i,0],rcond=None)[0] for i in range(len(y))])
    fixed = y.copy()
    fixed[:,1,3:6] += dv
    return fixed,dv


def reference(y,times):
    """DOP853 with a separately expressed Cartesian J2 force law."""
    def rhs(t,state):
        z = state.reshape(-1,6)
        x,y,h = z[:,:3].T
        rr = x*x+y*y+h*h
        k = 1.5*D.J2*D.RE**2/rr
        g = -D.MU/rr**1.5
        a = 1+k*(1-5*h*h/rr)
        return np.c_[z[:,3:],g*x*a,g*y*a,g*h*(a+2*k)].ravel()
    sol = solve_ivp(rhs,(0,times[-1]),y[:,:6].ravel(),method='DOP853',
                    t_eval=times,rtol=1e-13,atol=1e-11,max_step=35)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T.reshape(-1,2,6)


def study():
    OUT.mkdir(exist_ok=True,parents=True)
    y = start()
    fixed,dv = trim(y)
    rows = []
    data = {}
    for name,initial,j2 in [('kepler',y,0.),('J2',y,D.J2),('trim',fixed,D.J2)]:
        h = coast(initial,j2=j2)
        b = np.linalg.norm(h[:,:,1,:3]-h[:,:,0,:3],axis=-1)
        s = path(h)
        t = np.arange(len(h))*PERIOD/720
        data[name] = s[:,0]
        if j2:
            ref = reference(initial[0],t)
            print(name,'S1 max projection difference vs DOP853 (m)',abs(path(ref)-s[:,0]).max())
            from ephemeris import export
            export(h[:,0],OUT/name,step=PERIOD/720)
        for i,L in enumerate(LENGTHS):
            held = s[721:,i]
            correction = dv[i] if name=='trim' else np.zeros(3)
            rows.append(dict(orbit='S'+str(i+1),model=name,L_m=L,min_m=b[:,i].min(),
                          max_m=b[:,i].max(),rms_arm_m=np.sqrt(np.mean(held**2)),
                          max_arm_m=abs(held).max(),fraction_double_below_50cm=np.mean(2*abs(held)<.5),
                          dv_mm_s=1000*np.linalg.norm(correction),dx_m_s=correction[0],
                          dy_m_s=correction[1],dz_m_s=correction[2]))
        print(name,rows[-5])
    with (OUT/'geometry.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    np.savetxt(OUT/'S1.csv',np.column_stack([t,*data.values()]),delimiter=',',
               header='time_s,kepler_m,J2_m,trim_m',comments='',fmt='%.10f')


if __name__=='__main__':
    study()

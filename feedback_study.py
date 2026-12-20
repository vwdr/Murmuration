"""Paired nominal, noisy and biased trials. See journey/2026-12-20/feedback."""
import csv
import numpy as np
from feedback import DT, OUT, NAMES, simulate


def windows(trace,dv):
    """Disjoint 300 s windows, continuous piecewise-linear path, half-open burns."""
    time = np.arange(len(trace))*DT
    lost, interrupted = [],[]
    for left in np.arange(time[720],time[-1]-300,300):
        right = left+300
        a,b = np.searchsorted(time,[left,right])
        def edge(t,i):
            return trace[i-1]+(trace[i]-trace[i-1])*((t-time[i-1])/DT)
        peak = np.maximum(abs(edge(left,a)),abs(edge(right,b)))
        fail = np.maximum(peak,abs(trace[a:b]).max(0))>=.25
        lost.append(fail)
        interrupted.append(fail | (dv[a:b]>0).any(0))
    return np.sum(lost,0),np.sum(interrupted,0),len(lost)


def summarize(trace,sep,dv,sat,stats):
    x = trace[721:]
    lost,interrupted,total = windows(trace,dv)
    return dict(rms_m=np.sqrt(np.mean(x*x,0)),min_range_m=sep.min(0),
                pass_fraction=(abs(x)<.25).mean(0),geometry_lost=lost,
                with_burns_lost=interrupted,windows=np.full_like(lost,total),
                dv_mm_s=dv.sum(0)*1000,impulses=(dv>0).sum(0),saturated=sat)


def study():
    OUT.mkdir(exist_ok=True,parents=True)
    errors = np.random.default_rng(64000).normal(size=(128,3))*.0001
    rows = []
    for case,scale,bias in [('nominal',1.,0.),('noisy',3.,0.),('biased',1.,.0003)]:
        data = simulate(errors,64001,scale,bias)
        metrics = summarize(*data)
        print(case,'median RMS, delta-v, impulse count, mean lost windows and losses with thrust')
        for i,name in enumerate(NAMES):
            print(name,*[round(float(np.median(metrics[k][i])),5) for k in ('rms_m','dv_mm_s','impulses')],
                  *[round(float(metrics[k][i].mean()),3) for k in ('geometry_lost','with_burns_lost')])
            for j,error in enumerate(errors):
                row = dict(case=case,controller=name,trial=j,vx=error[0],vy=error[1],vz=error[2])
                row.update({k:v[i,j] for k,v in metrics.items()})
                if i>=3:
                    nis,nees,r2,v2,b,c = data[-1][i-3,j]
                    row.update(nis=nis,nees=nees,pos_rms_m=np.sqrt(r2),vel_rms_m_s=np.sqrt(v2),
                               path_bias_m=b,marginal_coverage=c)
                rows.append(row)
        print('NIS NEES r2 v2 bias coverage',data[-1].mean(1))
        for i in [3,4]:
            print(NAMES[i],'wins vs trim',sum(metrics['rms_m'][i]<metrics['rms_m'][1]))
        print('trigger cost wins',sum(metrics['dv_mm_s'][4]<metrics['dv_mm_s'][3]))
        np.savez(OUT/(case+'.npz'),trace=data[0],dv=data[2])
    with (OUT/'trials.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[-1],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    study()

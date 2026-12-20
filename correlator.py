"""Time-bandwidth averaging for a tracked, narrow field at inertial +Z."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import map_coordinates
from scipy.interpolate import CubicHermiteSpline
import dynamics as D
import instrument as ins
from radius import coords


def average(spline,center,seconds=90.,band=ins.BAND,order=3):
    """Integrate a flat-spectrum source over rectangular windows.

    Geometric delay at the phase center is perfectly tracked. Use equal
    sensitivity across frequency. Return the mean complex visibility and
    worst loss of a diagnostic point source over eight position angles.
    """
    x,w = leggauss(order)
    t = center[:,None]+(.5*seconds)*x
    b = D.baselines(spline(t))
    n = ins.PIX*ins.PAD
    spec = ins.fft(np.pad(ins.lens(),(n-ins.PIX)//2))
    signal = np.zeros((len(center),len(D.I)),complex)
    for z,weight in zip(x,w/2):
        sample = map_coordinates(spec,coords(b*(1+z*band*ins.WAVE/(2*ins.C))),order=1)
        signal += weight*np.einsum('ijk,j->ik',sample,w/2)
    # For an off-axis point, integrate frequency analytically at each time.
    losses = []
    for radius in [ins.THETA,ins.FIELD/2]:
        angles = np.arange(8)*np.pi/4
        lm = np.stack([np.cos(angles),np.sin(angles)])*radius
        delay = b[...,:2]@lm/ins.C
        fringe = np.exp(-2j*np.pi*ins.C/ins.WAVE*delay)*np.sinc(delay*band)
        losses.append(1-abs(np.einsum('ijka,j->ika',fringe,w/2)))
    return signal,np.stack(losses)


def windows(h,seconds):
    if D.DT%seconds: raise ValueError('Window must divide the command interval')
    times = np.arange(len(h))*D.DT
    spline = CubicHermiteSpline(times,h[...,:3],h[...,3:6])
    centers = np.arange(0,times[-1],seconds)+seconds/2
    return spline,centers,D.baselines(spline(centers))[...,:2]/ins.WAVE


def summarize(h,seed):
    g = np.random.default_rng([seed,633])
    e = g.normal(size=(2,D.STEPS*6,len(D.I)))
    noise = ins.SIGMA*np.sqrt(6)*(e[0]+1j*e[1])
    sky = ins.lens()
    result = []
    for dt in [90,15]:
        spline,t,uv = windows(h,dt)
        signal,loss = average(spline,t,dt,order=5)
        thermal = noise.reshape(len(t),-1,len(D.I)).mean(1)
        image = ins.dirty(uv,signal+thermal)
        result.append(dict(seconds=dt,ring_max_loss=loss[0].max(),edge_max_loss=loss[1].max(),
                           ring_p99_loss=np.quantile(loss[0],.99),
                           cosine=(image*sky).sum()/np.linalg.norm(image)/np.linalg.norm(sky)))
    return result


if __name__=='__main__':
    import csv
    from evaluate import simulate
    rows = []
    for policy in ['survey22','guard-survey22','rotate']:
        states = simulate(policy,range(60000,60016))[0]
        for seed,h in enumerate(states,60000):
            rows.extend(dict(policy=policy,seed=seed,**r) for r in summarize(h,seed))
        for dt in [90,15]:
            group = [r for r in rows if r['policy']==policy and r['seconds']==dt]
            print(policy,dt,'worst ring, edge, mean image cosine',
                  max(r['ring_max_loss'] for r in group),max(r['edge_max_loss'] for r in group),
                  np.mean([r['cosine'] for r in group]))
    with open('runs/guidance/integration.csv','w') as out:
        w = csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

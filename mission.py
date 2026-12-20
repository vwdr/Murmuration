"""Physical flight and virtual correlator shared by replay and external renderers."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicHermiteSpline
import dynamics as D
import instrument as ins
from evaluate import simulate
from calibration import reference_data, synchronize
from radius import coords, predict, station_phase, GRID, fit


def auto_camera(t):
    cuts = [900,3300,4500,5100,6030,6480]
    return [0,1,2,0,3,4,5][np.searchsorted(cuts,t,side='right')]


class Mission:
    def __init__(self, model='survey11', seed=40000):
        self.model,self.seed = model,seed
        h,u,_ = simulate(model,[seed])
        self.y,self.commands = h[0],u[0]
        self.times = np.arange(D.STEPS+1)*D.DT
        self.duration = self.times[-1]
        self.spline = CubicHermiteSpline(self.times,self.y[:,:,:3],self.y[:,:,3:6])
        middle = self.spline(self.times[:-1]+D.DT/2)
        self.b = D.baselines(middle)
        self.uv = self.b[:,:,:2]/ins.WAVE
        self.delay = self.b[:,:,2]/ins.C
        q = coords(self.b)
        edge = predict(ins.THETA/ins.ARC,coords(D.baselines(self.y)))
        signal = (edge[1:]+edge[:-1]+4*predict(ins.THETA/ins.ARC,q))/6
        # Matched noise in a controlled residual-path sensitivity experiment.
        g = np.random.default_rng([seed,177,1])
        re,im = g.normal(size=(2,*signal.shape))
        noise = ins.SIGMA*(re+1j*im)
        self.phase = np.stack([station_phase(seed,p) for p in (50,500)])
        self.vis = signal*self.phase+noise
        self.reference = reference_data(self.phase[1],seed,ins.SIGMA)
        estimate = synchronize(self.reference)
        # Correction is applied to the SAME noisy target data.
        self.vis = np.concatenate([self.vis,(self.vis[1]*estimate.conj())[None]])
        self.phase = np.concatenate([self.phase,(self.phase[1]*estimate.conj())[None]])
        self.sky = ins.lens()
        self.pairs = np.c_[D.I,D.J]
        self.separation = D.norm(D.baselines(self.y))[...,0].min(1)
        self.cost = (D.MASS-self.y[:,:,6]).sum(1)*1000
        # Coherence of the residual phase factors, before multiplying by sky signals.
        self.coherence = abs(self.phase.sum(2).cumsum(1))/(len(D.I)*np.arange(1,D.STEPS+1))
        self.radius = self.radius_history(q)

    def radius_history(self,q):
        # Only the measurements available at a given epoch enter its estimate.
        likelihood = []
        for r in GRID:
            template = predict(r,q)
            power = (abs(template)**2).sum(1).cumsum(0)
            dot = (self.vis[0]*template.conj()).real.sum(1).cumsum(0)
            likelihood.append(dot.clip(0)**2/power)
        value,flag = fit(np.stack(likelihood,axis=1))
        return np.where(flag,np.nan,value)

    def state(self,seconds):
        if not 0<=seconds<=self.duration:
            raise ValueError('Outside flight duration')
        xyz = self.spline(seconds)
        return xyz.mean(0),xyz-xyz.mean(0)

    @lru_cache(maxsize=6)
    def image(self,k,mode=0):
        if not 1<=k<=D.STEPS:
            raise ValueError('At least one completed exposure is required')
        return ins.dirty(self.uv[:k],self.vis[mode,:k])

    def export(self,path):
        meta = dict(schema='murmuration.flight.1',model=self.model,seed=self.seed,
                    frame='ECI, SI, right-handed',los=[0,0,1],wavelength_m=ins.WAVE,
                    integration_s=D.DT,station_rms_um=[50,500],visibility_modes=['50um','500um','corrected500um'],pairs=self.pairs.tolist(),
                    earth_radius_m=D.RE,frames=[])
        for k,t in enumerate(self.times):
            center,r = self.state(t)
            v = self.y[k,:,3:6]
            frame = dict(time_s=float(t),origin_m=center.tolist(),offset_m=r.tolist(),
                         velocity_m_s=(v-v.mean(0)).tolist(),mass_kg=self.y[k,:,6].tolist())
            if k<D.STEPS:
                frame['thrust_N'] = (self.commands[k]*D.THRUST).tolist()
            if k:
                z = self.vis[:,k-1]
                frame['exposure'] = dict(uv_lambda=self.uv[k-1].tolist(),
                        delay_s=self.delay[k-1].tolist(),
                        reference_jy=np.stack([self.reference[k-1].real,self.reference[k-1].imag],-1).tolist(),
                        visibility_jy=np.stack([z.real,z.imag],-1).tolist(),
                        radius_arcsec=float(self.radius[k-1]) if np.isfinite(self.radius[k-1]) else None)
            meta['frames'].append(frame)
        Path(path).write_text(json.dumps(meta,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    m = Mission()
    m.export('runs/flight.json')
    print('Flight, phase coherence, fitted radius (arcsec)',m.model,m.seed,m.coherence[:,-1],m.radius[-1])
    for i in [0,1]:
        a = m.image(80,i)
        print('Map cosine',i,(a*m.sky).sum()/np.linalg.norm(a)/np.linalg.norm(m.sky))

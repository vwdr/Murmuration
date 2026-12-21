"""Recorded trajectory 70000, including the real mask and 0.638 arcsec data."""
import subprocess
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from PIL import ImageDraw
from local_study import OUT, D, I, predict, coords, station_phase
from flight import Viewer, heat, stamp, uv_plot, INK
from scenery import Camera, space, text, WHITE, GRAY
from spacecraft import fleet


def replay():
    with np.load(OUT/'prior-fixed_ensemble.npz') as f:
        y,u,mask = f['h'][0],f['u'][0],f['mask'][0]
    times = np.arange(81)*90
    s = CubicHermiteSpline(times,y[...,:3],y[...,3:6])
    viewer = Viewer(SimpleNamespace(spline=s,commands=u,duration=7200))
    b = D.baselines(y)
    mid = (b[1:]+b[:-1])/2
    edge = predict(.638,coords(b))
    signal = .15*(edge[1:]+edge[:-1]+4*predict(.638,coords(mid)))/6
    real,imag = np.random.default_rng([70000,177,1]).normal(size=(2,80,28))
    vis = signal*station_phase(70000,50)+I.SIGMA*(real+1j*imag)
    uv = mid[...,:2]/I.WAVE
    print('samples',mask.sum(),'peak Mλ',abs(uv[mask]).max()/1e6)
    output = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1600x900','-r','24','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(OUT/'LocalFlight.mp4')],stdin=subprocess.PIPE)
    previous = -1
    for frame in range(24*35):
        sec = frame/24
        t = np.interp(sec,[0,6,21,32,35],[0,540,4320,7200,7200])
        k = int(t//90)
        r = s(t)
        center = r.mean(0)
        p = r-center
        if sec<6:
            img = viewer.orbit(t,center,p,k)
        else:
            az = .3+t/5200
            cam = Camera(4250*np.array([np.cos(az)*.6,np.sin(az)*.6,.8]),np.zeros(3),1740,(464,420))
            img = space(cam)
            d = ImageDraw.Draw(img)
            nodes = cam.project(p)[0]
            path = s(np.linspace(max(0,t-1450),t,36))
            tail = cam.project(path-path.mean(1,keepdims=True))[0]
            for j in range(8):
                d.line([tuple(z) for z in tail[:,j]],fill='#659fce',width=2)
            dist = np.linalg.norm(p-p[0],axis=-1)
            nearby = [j for j in np.argsort(dist)[1:4] if dist[j]<D.RANGE]
            for j in nearby:
                d.line([tuple(nodes[0]),tuple(nodes[j])],fill='#ffcb83',width=2)
            img = fleet(img,cam,p,17.)
            d = ImageDraw.Draw(img)
            for j,(x,y0) in enumerate(nodes):
                text(d,x,y0-30,f'M{j+1:02}',16,WHITE if not j or j in nearby else GRAY,'mono','mm')
            img.paste(INK,(936,0,1600,900))
            use = mask[:k]
            n = int(use.sum())
            if sec<21:
                uv_plot(img,uv[:k][use].reshape(-1,1,2),(1256,418),528)
                text(d,1256,735,'u, v      0.5 Mλ / div',18,GRAY,'mono','mm')
            else:
                if n!=previous:
                    dirty = heat(I.dirty(uv[:k][use],vis[:k][use])/.15,536)
                    previous = n
                img.paste(dirty,(988,149))
                text(d,990,728,'Dirty image',21)
                text(d,1520,728,'3 arcsec    0.15 Jy',18,GRAY,'mono','rm')
            stamp(d,t,f'M01     /     {len(nearby)} nearest neighbors',
                  f'Vehicles ×17     Fleet propellant {(D.MASS-y[k,:,6]).sum()*1000:.2f} g',
                  f'{n} visibilities    1.3 mm')
        if frame in (390,800):
            img.save(OUT/f'frame{frame}.png')
        output.stdin.write(img.tobytes())
    output.stdin.close()
    if output.wait():
        raise RuntimeError('Encoder failed')


if __name__=='__main__':
    replay()

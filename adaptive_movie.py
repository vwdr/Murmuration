"""Replay the first held release, 73000. Ghost marks are static guidance positions."""
import subprocess
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from PIL import ImageDraw
from adaptive_study import OUT, D, CUT
from adaptive import BANK
from flight import Viewer, stamp, INK
from scenery import Camera, space, text, WHITE, GRAY
from spacecraft import fleet


def animate():
    folder = OUT/'held'
    with np.load(folder/'adapt1.35.npz') as f:
        h,u,weights = f['h'][0],f['u'][0],f['weights'][0]
    with np.load(folder/'static.npz') as f:
        static = f['h'][0]
    times = D.DT*np.arange(D.STEPS+1)
    def spline(y):
        return CubicHermiteSpline(times,y[...,:3],y[...,3:6])
    s,control = spline(h),spline(static)
    viewer = Viewer(SimpleNamespace(spline=s,commands=u,duration=7200))
    video = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1600x900','-r','24','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(OUT/'AdaptiveFlight.mp4')],stdin=subprocess.PIPE)
    for frame in range(32*24):
        t = np.interp(frame/24,[0,5,12,15,30,32],[0,600,2880,2880,7200,7200])
        k = int(t//90)
        r = s(t)
        center = r.mean(0)
        p = r-center
        if frame<120:
            img = viewer.orbit(t,center,p,k)
        else:
            az = .34+t/6500
            cam = Camera(4450*np.array([np.cos(az)*.6,np.sin(az)*.6,.8]),np.zeros(3),1640,(464,414))
            img = space(cam)
            d = ImageDraw.Draw(img)
            nodes = cam.project(p)[0]
            path = s(np.linspace(max(0,t-1350),t,36))
            tail = cam.project(path-path.mean(1,keepdims=True))[0]
            base = control(t)-center
            ghost = cam.project(base)[0]
            for i,(x,y) in enumerate(ghost):
                d.line([tuple(z) for z in tail[:,i]],fill='#659fce',width=2)
                if k>=CUT:
                    d.line([(x,y),tuple(nodes[i])],fill='#efb96a')
                    d.ellipse((x-5,y-5,x+5,y+5),outline='#efb96a',width=2)
            img = fleet(img,cam,p,17.)
            d = ImageDraw.Draw(img)
            for i,(x,y) in enumerate(nodes):
                text(d,x,y-25,f'M{i+1:02}',16,WHITE,'mono','mm')
            img.paste(INK,(924,0,1600,900))
            w = weights if k>=CUT else np.full_like(weights,.1)
            text(d,1000,125,'Local weights',25)
            text(d,1536,125,'Radius (arcsec)',17,GRAY,'mono','rm')
            for j,(rad,width) in enumerate(BANK):
                x = 1062+j*48
                if not j%2:
                    text(d,x+24,192,f'{rad:.2f}',18,WHITE,'mono','mm')
                text(d,x,230,f'{width:.1f}',14,GRAY,'mono','mm')
                for i in range(8):
                    y = 274+i*50
                    color = tuple((np.array([12,23,42])+np.array([160,187,203])*np.sqrt(w[i,j])).astype(int))
                    d.rectangle((x-21,y-20,x+21,y+20),fill=color)
                    if not j:
                        text(d,1016,y,f'M{i+1:02}',16,WHITE,'mono','rm')
            text(d,1016,230,'Width ×',15,GRAY,'mono','rm')
            text(d,1042,704,'0%',15,GRAY,'mono')
            text(d,1510,704,'100%',15,GRAY,'mono','rm')
            for j in range(360):
                color = tuple((np.array([12,23,42])+np.array([160,187,203])*np.sqrt(j/359)).astype(int))
                d.line((1086+j,698,1086+j,709),fill=color)
            distance = np.linalg.norm(p-base,axis=1).mean()
            stamp(d,t,'Adaptive flight     /     Vehicles ×17',
                  f'Mean displacement from static policy   {distance:.1f} m',
                  'Local update   00:48:00')
        if frame==734:
            img.save(OUT/'Adaptation.png')
        video.stdin.write(img.tobytes())
    video.stdin.close()
    if video.wait():
        raise RuntimeError('Encoder failed')


if __name__=='__main__':
    animate()

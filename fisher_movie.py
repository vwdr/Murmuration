"""Worst nominal release by paired Fisher minus raw radius error."""
import csv
import subprocess
import numpy as np
from PIL import ImageDraw
from scipy.interpolate import CubicHermiteSpline
from scenery import Camera, space, text, WHITE, GRAY
from spacecraft import fleet
from flight import stamp, INK
from fisher_study import CACHE, ROOT, D, STARTS, MODES, CUT

GOLD, BLUE = '#edb367', '#85c8f2'


def render():
    with open(ROOT/'trials.csv') as f:
        rows = list(csv.DictReader(f))
    mae = np.array([float(r['mae_mas']) for r in rows]).reshape(4,4,6,len(STARTS))
    delta = mae[:,0,3]-mae[:,0,0]
    i = delta.mean(0).argmax()
    sky = delta[:,i].argmax()
    target = (.573, .707)[sky//2]
    picks = [((sky%2)*4*6+MODES.index(m))*len(STARTS)+i for m in ('raw','fisher')]
    with np.load(CACHE/f'{target}.npz') as f:
        h = f['h'][picks]
    trace = np.load(CACHE/'forecasts.npy').reshape(4,4,6,len(STARTS),12,D.N,3)
    sd = trace[sky,0,[0,3],i].mean(2)
    print('Release, target, angle, error difference', STARTS[i], target, sky%2*90, delta[sky,i])
    print('Mean station SD, mas', sd[:,0,0], sd[:,-1,2])
    times = np.arange(D.STEPS+1)*D.DT
    path = CubicHermiteSpline(times, h[..., :3], h[..., 3:6], axis=1)
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1600x900','-r','24','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(CACHE/'Fisher.mp4')], stdin=subprocess.PIPE)
    for frame in range(384):
        t = np.interp(frame, [0, 72, 336], [0, CUT*D.DT, times[-1]])
        completed = int(t/D.DT)
        angle = 1.2+frame/520
        eye = 4350*np.array([.6*np.cos(angle), .6*np.sin(angle), .8])
        camera = Camera(eye, np.zeros(3), 1650, (476, 391))
        img = space(camera)
        trail = path(np.linspace(max(0, t-1560), t, 52))
        center = trail[1].mean(1, keepdims=True)
        screen = camera.project(trail-center)[0]
        d = ImageDraw.Draw(img)
        for deputy in range(D.N):
            d.line([tuple(p) for p in screen[1, :, deputy]], fill=BLUE, width=2)
            if completed>=CUT:
                x,y = screen[0, -1, deputy]
                d.ellipse((x-6,y-6,x+6,y+6), outline=GOLD, width=2)
        img = fleet(img, camera, trail[1, -1]-center[-1], 15.)
        img.paste(INK, (944,0,1600,900))
        d = ImageDraw.Draw(img)
        text(d, 994, 100, 'Mean local radius uncertainty', 24)
        text(d, 1535, 100, 'mas', 19, GRAY, 'mono', 'rm')
        for y in range(10, 36, 5):
            py = 675-(y-10)*18
            d.line((1040,py,1530,py), fill='#263747')
            text(d,1025,py,y,17,GRAY,'mono','rm')
        for j in range(0,13,3):
            text(d,1040+490*j/12,700,48+6*j,16,GRAY,'mono','mm')
        text(d,1285,742,'Elapsed minutes',16,GRAY,'mono','mm')
        if completed>=CUT:
            k = (completed-CUT)//4
            for j, color in enumerate((GOLD,BLUE)):
                points = np.r_[sd[j,0,0],sd[j,:k,2]]
                xy = [(1040+490*n/12,675-(v-10)*18) for n,v in enumerate(points)]
                if k:
                    d.line(xy, fill=color, width=3)
                x,y = xy[-1]
                d.ellipse((x-4,y-4,x+4,y+4),fill=color)
                text(d,994+290*j,163,('Raw','Fisher')[j]+f'   {points[-1]:.2f}',19,color,'mono')
        stamp(d,t,f'{STARTS[i]}    /    {target} arcsec', 'Vehicles ×15', 'Local update   00:48:00')
        if frame==336:
            img.save(ROOT/'Fisher.png')
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('Encoder failed')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(CACHE/'Fisher.mp4'),'-vf','scale=960:540',
                    '-crf','28','-movflags','+faststart',str(ROOT/'Fisher.mp4')],check=True)


if __name__=='__main__':
    render()

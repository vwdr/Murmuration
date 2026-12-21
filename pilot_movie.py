"""Adverse release 77025. Paired postflight errors stay fixed through playback."""
import subprocess
from pathlib import Path
import numpy as np
from PIL import ImageDraw
from scipy.interpolate import CubicHermiteSpline
from scenery import Camera, space, text, WHITE, GRAY
from spacecraft import fleet
from flight import stamp, INK
from dynamics import DT, STEPS

ROOT = Path('evidence/learning')
GOLD, BLUE = '#f2bb70', '#8dcfff'


def render():
    times = np.arange(STEPS+1)*DT
    ids = np.array([3, 6])*48+25  # frozen evaluator order, BC11 and warm11
    with np.load('runs/learning/flights.npz') as f:
        h = f['h'][ids].swapaxes(0, 1)
    path = CubicHermiteSpline(times, h[..., :3], h[..., 3:6])
    errors = 1000*abs(np.load(ROOT/'fits.npz')['radius'][ids]-.731)
    print('MAE, mas', errors.mean(1))
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1600x900','-r','24','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
        '-movflags','+faststart','runs/learning/77025.mp4'], stdin=subprocess.PIPE)
    for frame in range(336):
        t = min(7200., 2880+4320*frame/288)
        angle = .5+frame/560
        eye = np.array([.66*np.cos(angle), .66*np.sin(angle), .75])*4400
        camera = Camera(eye, np.zeros(3), 1720, (478, 398))
        img = space(camera)
        trail = path(np.linspace(max(2880, t-1800), t, 48))
        projected = camera.project(trail-trail[:, 1:2].mean(2, keepdims=True))[0]
        ref, actual = projected[-1]
        d = ImageDraw.Draw(img)
        for i, (x, y) in enumerate(ref):
            d.line([tuple(p) for p in projected[:, 1, i]], fill=BLUE, width=2)
            d.line([(x, y), tuple(actual[i])], fill=GOLD, width=1)
            d.ellipse((x-6,y-6,x+6,y+6), outline=GOLD, width=2)
        base, xyz = trail[-1]
        img = fleet(img, camera, xyz-xyz.mean(0), 15.)
        img.paste(INK, (960,0,1600,900))
        d = ImageDraw.Draw(img)
        text(d, 1010, 105, 'Postflight radius error', 26)
        text(d, 1535, 105, 'mas', 20, GRAY, 'mono', 'rm')
        for j in range(5):
            x = 1080+100*j
            text(d, x, 177, 10*j, 16, GRAY, 'mono', 'mm')
            d.line((x,205,x,684), fill='#273746')
        for i, (a,b) in enumerate(errors.T):
            y = 228+i*62
            text(d, 1030,y, f'{i+1:02}', 17, GRAY, 'mono', 'mm')
            for delta, value, color in [(-6,a,GOLD),(6,b,BLUE)]:
                d.line((1080,y+delta,1080+value*10,y+delta), fill=color, width=6)
        text(d,1010,738,'Imitation   %.2f'%errors[0].mean(),18,GOLD,'mono')
        text(d,1535,738,'Warm RL   %.2f'%errors[1].mean(),18,BLUE,'mono','rm')
        stamp(d,t,'Warm RL    /    Vehicles ×15',
              'Mean distance from imitation   %.1f m'%np.linalg.norm(xyz-base,axis=1).mean(),
              '77025   /   Seed 11')
        if frame == 288:
            img.save(ROOT/'77025.png')
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('Encoder failed')
    subprocess.run(['ffmpeg','-v','error','-y','-i','runs/learning/77025.mp4','-vf','scale=960:540',
                    '-crf','26','-movflags','+faststart',str(ROOT/'77025.mp4')],check=True)


if __name__ == '__main__':
    render()

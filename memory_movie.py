"""Flight 80051 with sky-plane samples from completed exposures only."""
import subprocess
import numpy as np
from PIL import ImageDraw
from scipy.interpolate import CubicHermiteSpline
from scenery import Camera, space, text, WHITE, GRAY
from spacecraft import fleet
from flight import stamp, INK
from fourier_memory import coverage, I
from memory_study import CACHE, ROOT, D, STARTS, MODES, observing, CUT

GOLD, BLUE = '#edb367', '#85c8f2'


def render():
    picks = [MODES.index(m)*len(STARTS)+STARTS.index(80051) for m in ('raw', 'online')]
    with np.load(CACHE/'trajectories.npz') as f:
        h, u = f['h'][picks], f['u'][picks]
    mask = observing(u)
    mid = D.baselines((h[:, 1:]+h[:, :-1])/2)
    times = np.arange(D.STEPS+1)*D.DT
    path = CubicHermiteSpline(times, h[..., :3], h[..., 3:6], axis=1)
    extent = 250*np.ceil(abs(mid[..., :2]).max()/I.WAVE/250000)
    print('Axis extent in kilowavelengths', extent)
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1600x900','-r','24','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(CACHE/'80051.mp4')], stdin=subprocess.PIPE)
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
        for i in range(D.N):
            d.line([tuple(p) for p in screen[1, :, i]], fill=BLUE, width=2)
            if completed>=CUT:
                x,y = screen[0, -1, i]
                d.ellipse((x-6,y-6,x+6,y+6), outline=GOLD, width=2)
        img = fleet(img, camera, trail[1, -1]-center[-1], 15.)
        img.paste(INK, (944,0,1600,900))
        d = ImageDraw.Draw(img)
        text(d, 994, 91, 'Fourier coverage', 26)
        text(d, 1540, 91, f'±{extent:.0f} kλ', 19, GRAY, 'mono', 'rm')
        d.line((994,410,1540,410), fill='#475261')
        d.line((1267,137,1267,683), fill='#475261')
        text(d,1540,430,'u',17,GRAY,'mono','rm')
        text(d,1281,137,'v',17,GRAY,'mono')
        counts = []
        for j, color in enumerate((GOLD, BLUE)):
            b = mid[j, :completed][mask[j, :completed]]
            counts.append(coverage(b))
            points = b[:, :2]*[273,-273]/(1000*I.WAVE*extent)
            for p in (points, -points):
                for x,y in p+[1267,410]:
                    d.rectangle((x-1,y-1,x+1,y+1), fill=color)
        text(d,994,728,f'Raw  {counts[0]} cells',19,GOLD,'mono')
        text(d,1540,728,f'Memory  {counts[1]} cells',19,BLUE,'mono','rm')
        stamp(d,t,'80051    /    0.573 arcsec', 'Vehicles ×15', 'Local update   00:48:00')
        if frame==336:
            img.save(ROOT/'80051.png')
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('Encoder failed')
    print('Final cell totals', counts)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(CACHE/'80051.mp4'),'-vf','scale=960:540',
                    '-crf','28','-movflags','+faststart',str(ROOT/'80051.mp4')],check=True)


if __name__=='__main__':
    render()

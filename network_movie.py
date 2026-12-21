"""Replay the forced receiver outage in release 88012, smaller rotated source."""
import subprocess
import numpy as np
from PIL import ImageDraw
from scipy.interpolate import CubicHermiteSpline
from scenery import Camera, space, text, WHITE, GRAY
from spacecraft import fleet
from flight import stamp, INK
from network_study import CACHE,ROOT,STARTS,POLICIES,D,CUT,ARC
from network import scenarios,neighbors

BLUE,GOLD = '#88c8ed','#f2ba72'


def render():
    seed = 88012
    rx = seed%D.N
    index = (3*len(POLICIES)+POLICIES.index(('collective',0)))*len(STARTS)+STARTS.index(seed)
    with np.load(CACHE/'0.573.npz') as archive:
        h,u,angles = [archive[k][index] for k in ('h','u','angles')]
    links,_ = scenarios([seed])
    eps = np.random.default_rng([seed,800]).normal(size=(D.STEPS+1,D.N,6))*np.array([.01]*3+[.0001]*3)
    packets = []
    for k in range(CUT,D.STEPS):
        state = h[k].copy()
        state[:,:6] += eps[k]
        ids,_,heard,_ = neighbors(state[None],links[:,k])
        packets.append(ids[0,rx,heard[0,rx]])
    assert all(len(p)==0 for p in packets[16:24])
    assert not u[CUT+16:CUT+24,rx].any()
    print('Release',seed,'receiver',rx+1,'RMS arcsec',np.sqrt(np.mean(angles**2))/ARC)
    path = CubicHermiteSpline(np.arange(D.STEPS+1)*D.DT,h[...,:3],h[...,3:6])
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1600x900','-r','24','-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(CACHE/'Outage.mp4')],stdin=subprocess.PIPE)
    for frame in range(384):
        t = np.interp(frame,[0,120,216,360],[2880,4320,5040,7200])
        k = min(47,int(t/D.DT)-CUT)
        az = .4+frame/490
        eye = 4600*np.array([.65*np.cos(az),.65*np.sin(az),.76])
        camera = Camera(eye,np.zeros(3),1620,(474,394))
        img = space(camera)
        trail = path(np.linspace(max(0,t-1200),t,40))
        trail -= trail.mean(1,keepdims=True)
        screen = camera.project(trail)[0]
        d = ImageDraw.Draw(img)
        for i in range(D.N):
            d.line([tuple(p) for p in screen[:,i]],fill=GOLD if i==rx else BLUE,width=2)
        x,y = screen[-1,rx]
        for source in packets[k]:
            d.line([(x,y),tuple(screen[-1,source])],fill='#567c97',width=2)
        img = fleet(img,camera,trail[-1],16.)
        img.paste(INK,(944,0,1600,900))
        d = ImageDraw.Draw(img)
        d.ellipse((x-26,y-26,x+26,y+26),outline=GOLD,width=2)
        text(d,x,y-44,f'M{rx+1:02}',17,GOLD,'mono','mm')
        text(d,995,116,'Incoming links',25)
        text(d,1538,116,f'{len(packets[k])} / 3',22,GOLD,'mono','rm')
        text(d,995,414,'Pointing error',25)
        text(d,1538,414,'arcsec RMS',18,GRAY,'mono','rm')
        for base,step,levels in [(344,52,[0,1,2,3]),(662,5,[0,10,20,30,40])]:
            for level in levels:
                yy = base-level*step
                text(d,1027,yy,level,16,GRAY,'mono','rm')
                d.line((1044,yy,1524,yy),fill='#283649')
        for j in range(k+1):
            xx = 1044+10*j
            d.rectangle((xx,344-52*len(packets[j]),xx+7,344),fill=BLUE)
        completed = int(t/D.DT)-CUT
        for i in [*range(rx),*range(rx+1,D.N),rx]:
            points = [(1049+j*10,662-5*v/ARC) for j,v in enumerate(angles[:completed,i])]
            if len(points)>1:
                d.line(points,fill=GOLD if i==rx else '#53687b',width=3 if i==rx else 1)
        for j in range(0,49,8):
            text(d,1044+j*10,698,48+int(1.5*j),16,GRAY,'mono','mm')
        text(d,1284,744,'Elapsed minutes',16,GRAY,'mono','mm')
        stamp(d,t,f'M{rx+1:02}    /    {seed}', 'Vehicles ×16',
              'Receiver offline' if 16<=k<24 else '0.573 arcsec')
        if frame==184:
            img.save(ROOT/'Outage.png')
        enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError('Encoder failed')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(CACHE/'Outage.mp4'),'-vf','scale=960:540',
                    '-crf','28','-movflags','+faststart',str(ROOT/'Outage.mp4')],check=True)


if __name__=='__main__':
    render()

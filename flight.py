"""Native observatory replay. Camera motion never enters the orbital solver."""
import argparse
import subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from scenery import W,H,Camera,WHITE,MINT,GRAY,GOLD,space,earth,text,unit
from spacecraft import fleet
from mission import Mission
import dynamics as D
import instrument as ins

VIEWS = ['Earth orbit','Formation','Tracking camera','Aperture synthesis','Phase comparison','Calibration']
PAIR = 2  # M01 to M04 in upper-triangle order
LINE = '#284159'


def header(img,view,t,m):
    d = ImageDraw.Draw(img,'RGBA')
    d.rectangle((0,0,W,86),(3,8,16,185))
    d.line((48,85,1552,85),fill=LINE)
    for i in range(3):
        x = 61+i*11
        d.line((x-9,48,x,34,x+9,48),fill=MINT,width=2)
    text(d,112,43,'MURMURATION',21,WHITE,'bold')
    text(d,355,43,f'0{view+1}   /   {VIEWS[view].upper()}',17,MINT,'mono')
    text(d,1230,43,'SIMULATION    •    1.3 mm',15,GRAY,'mono','rm')
    text(d,1548,43,f'T + {int(t//3600):02}:{int(t//60)%60:02}:{int(t)%60:02}',21,WHITE,'mono','rm')
    d.rectangle((0,792,W,H),(3,8,16,220))
    d.line((48,794,1552,794),fill=LINE,width=2)
    d.line((48,794,48+1504*t/m.duration,794),fill=MINT,width=3)
    return d


def legend(d,x,y,key,val,color=WHITE):
    text(d,x,y,key.upper(),14,GRAY,'mono')
    text(d,x,y+34,val,24,color,'bold')


def corner(d,x,y,w,c):
    for a in [-1,1]:
        for b in [-1,1]:
            d.line((x+a*w*.75,y+b*w,x+a*w,y+b*w,x+a*w,y+b*w*.75),fill=c,width=2)


def heat(a,size,truth=False):
    # Fixed 3-arcsecond crop. Signed visibility maps use blue for negatives.
    q = a.shape[0]//2
    p = round(1.5*ins.ARC/ins.DX)
    a = a[q-p:q+p,q-p:q+p][::-1]
    v = np.asarray(Image.fromarray(a.astype('f')).resize((size,size),Image.Resampling.BICUBIC))
    if truth:
        v = v/v.max()*.085
    knots = [-.06,-.018,0,.012,.032,.06,.085]
    rgb = [(68,122,196),(24,43,82),(4,8,17),(63,30,42),(187,74,36),(255,172,72),(255,248,198)]
    return Image.fromarray(np.stack([np.interp(v,knots,c) for c in zip(*rgb)],-1).astype('uint8'))


def uv_plot(img,uv,xy,size,role=None):
    x,y = xy
    d = ImageDraw.Draw(img,'RGBA')
    for r in np.arange(1,5)*size/8:
        d.ellipse((x-r,y-r,x+r,y+r),outline='#1a3144',width=1)
    d.line((x-size/2,y,x+size/2,y),fill=LINE)
    d.line((x,y-size/2,x,y+size/2),fill=LINE)
    for sign in (-1,1):
        a = uv*np.array([1,-1])*sign*size/(2*1.25e6)+xy
        for u,v in a[:-1].reshape(-1,2):
            d.point((u,v),fill='#5fbea9')
        for u,v in a[-1]:
            d.ellipse((u-2,v-2,u+2,v+2),fill=MINT)
        if role is not None:
            u,v = a[-1,role]
            d.ellipse((u-6,v-6,u+6,v+6),outline=GOLD,width=2)


class Viewer:
    def __init__(self,mission):
        self.m = mission
        self.yaw,self.elevation,self.zoom = 0.,0.,1.
        self.links = True
        self.follow = 0

    @lru_cache(maxsize=16)
    def image(self,k,size,mode):
        if mode==-1: return heat(self.m.sky,size,True)
        if k==0: return Image.new('RGB',(size,size),'#040811')
        return heat(self.m.image(k,mode),size)

    def camera(self,view,t,origin,p):
        # The sky and planet are artistic context. The orbit determines the Earth direction.
        a = np.arctan2(origin[1],origin[0])
        i = self.follow
        u = t/self.m.duration
        azi = a+.318+.081*np.sin(u*10)+self.yaw
        h = .174+.085*np.sin(u*14)+self.elevation
        axis = np.array([np.cos(azi)*np.cos(h),np.sin(azi)*np.cos(h),np.sin(h)])
        cam = Camera(p[i]+axis*(19.6/self.zoom),p[i],2110,(633,449),bank=-.103)
        if view==0: return cam,p[[i]],1.
        if view==2:
            f = min(57000,56*np.linalg.norm(p[3]-p[0]))*self.zoom
            return Camera(p[0],p[3],f,(517,437),bank=.21),p[[3]],1.
        a = self.yaw+.26+t/self.m.duration*1.07
        e = np.clip(1.04+self.elevation,.12,1.54)
        r = np.max(np.linalg.norm(p,axis=-1))
        eye = np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])*r*5.55/self.zoom
        cam = Camera(eye,np.zeros(3),1570,(555,453))
        return cam,p,16.

    def orbit(self,t,origin,p,k):
        i = self.follow
        cam,centers,scale = self.camera(0,t,origin,p)
        img = space(cam)
        earth(img,cam,origin)
        img = fleet(img,cam,p[[i]],detail=True)
        d = header(img,0,t,self.m)
        text(d,53,142,f'M{1+i:02}   /   EXTERIOR',16,MINT,'mono')
        text(d,50,197,'Eight telescopes, one aperture',39,WHITE,'bold')
        text(d,53,245,'Each spacecraft steers from local measurements.',21,GRAY)
        legend(d,52,829,'Altitude',f'{(np.linalg.norm(origin+p[i])-D.RE)/1000:,.1f} km')
        legend(d,332,829,'Orbital speed',f'{np.linalg.norm(self.m.spline(t,1)[i])/1000:.3f} km/s')
        force = np.linalg.norm(self.m.commands[min(k,D.STEPS-1),i])*D.THRUST*1000
        legend(d,636,829,'Thrust'+(' · last' if k==80 else ''),f'{force:.2f} mN',MINT)
        legend(d,908,829,'Antenna concept','3 m reflector')
        legend(d,1230,829,'Pointing','Inertial +Z')
        return img

    def formation(self,t,origin,p,k):
        cam,centers,scale = self.camera(1,t,origin,p)
        img = space(cam)
        nodes,z = cam.project(p)
        d = ImageDraw.Draw(img,'RGBA')
        if self.links:
            for j,(i,l) in enumerate(self.m.pairs):
                d.line([tuple(nodes[i]),tuple(nodes[l])],fill=(105,189,226,56),width=1)
            d.line([tuple(nodes[0]),tuple(nodes[3])],fill=GOLD,width=2)
        a = self.m.spline(np.linspace(max(0,t-1350),t,28))
        trail = cam.project(a-a.mean(1,keepdims=True))[0]
        for i in range(D.N):
            d.line([tuple(pt) for pt in trail[:,i]],fill=(114,227,202,145),width=2)
        img = fleet(img,cam,p,scale)
        d = header(img,1,t,self.m)
        for i,(x,y) in enumerate(nodes):
            text(d,x+6,y-26,f'M{i+1:02}',16,GOLD if i in [0,3] else WHITE,'mono','mm')
        text(d,54,134,'FLEET CENTER   /   16× VEHICLE SIZE',15,GRAY,'mono')
        d.rectangle((1076,106,1550,771),fill=(7,16,30,230))
        text(d,1105,149,'Fourier coverage',29,WHITE,'bold')
        text(d,1106,190,'28 pairs per exposure',19,GRAY)
        if k: uv_plot(img,self.m.uv[:k],(1310,402),365,PAIR)
        text(d,1106,621,'M01  /  M04',17,GOLD,'mono')
        text(d,1106,664,'Each pair samples two mirrored',20,WHITE)
        text(d,1106,694,'points in the Fourier plane.',20,WHITE)
        text(d,1106,739,'Radius 1.25 million wavelengths',15,GRAY,'mono')
        legend(d,52,829,'Closest pair now',f'{D.norm(D.baselines(p)).min():.1f} m')
        legend(d,370,829,'Longest baseline',f'{D.norm(D.baselines(p)).max():,.1f} m')
        legend(d,719,829,'Fleet fuel used',f'{np.interp(t,self.m.times,self.m.cost):.2f} g')
        legend(d,1030,829,'Exposures',f'{k} / 80')
        legend(d,1298,829,'Visibilities',f'{28*k:,}',MINT)
        return img

    def tracking(self,t,origin,p,k):
        gap = p[3]-p[0]
        r = np.linalg.norm(gap)
        # Sky pointing and tracking camera axes are deliberately distinct.
        cam,centers,scale = self.camera(2,t,origin,p)
        f = cam.focal
        img = space(cam)
        img = fleet(img,cam,p[[3]],detail=True)
        d = header(img,2,t,self.m)
        corner(d,517,437,265,MINT)
        text(d,52,133,'M01    /    AUXILIARY CAMERA',17,MINT,'mono')
        text(d,517,735,'M04',20,WHITE,'mono','mm')
        text(d,927,179,'One pair of telescopes',37,WHITE,'bold')
        text(d,928,234,'The same wave reaches each receiver',22,GRAY)
        text(d,928,267,'at a slightly different time.',22,GRAY)
        delay = -gap[2]/ins.C
        text(d,928,338,'GEOMETRIC DELAY   /   M04 MINUS M01',16,GOLD,'mono')
        text(d,923,405,f'{delay*1e9:+.2f} ns',60,WHITE,'thin')
        for i,label in enumerate(['M01','M04']):
            y = 524+i*74
            text(d,928,y,label,17,MINT if not i else GOLD,'mono')
            x = np.linspace(1007,1530,524)
            center = 1268+delay*1e9*.54*i
            if abs(center-1268)>224: center = 1268+np.sign(center-1268)*224
            signal = np.exp(-((x-center)/32)**2)*np.cos((x-center)*.59)
            d.line(list(zip(x.tolist(),(y-26*signal).tolist())),fill=MINT if not i else GOLD,width=2)
        text(d,928,680,'Schematic wave packets • delay exaggerated',18,GRAY)
        text(d,928,717,'A correlator aligns the signals before combining them.',19,WHITE)
        legend(d,52,829,'Camera field',f'{np.degrees(2*np.arctan(W/2/f)):.2f}°')
        legend(d,360,829,'Slant range',f'{r:.1f} m')
        legend(d,690,829,'Projected baseline',f'{np.linalg.norm(gap[:2]):.1f} m')
        legend(d,1028,829,'Closing speed',f'{-unit(gap)@(self.m.spline(t,1)[3]-self.m.spline(t,1)[0]):+.3f} m/s')
        legend(d,1334,829,'Integration','90 s')
        return img

    def science(self,t,k,view):
        m = self.m
        img = Image.new('RGB',(W,H),'#050a14')
        d = header(img,view,t,m)
        title = 'Reconstructing an Einstein ring' if view==3 else 'When the array loses phase alignment'
        if view==5: title = 'Recovering the ring with a reference signal'
        text(d,52,146,title,40,WHITE,'bold')
        desc = ('The foreground mass bends light from an extended source into a ring.' if view==3 else
                'Same flight, same thermal noise. Only the residual path error changes.')
        if view==5: desc = 'A simulated 0.20 Jy point reference lets the array estimate and remove station phase errors.'
        text(d,53,202,desc,21,GRAY)
        captions = ['Ray-traced sky','Fourier samples','Array image'] if view==3 else ['Ray-traced sky','50 µm RMS per station','500 µm RMS per station']
        if view==5: captions = ['Uncorrected array','Residual phase','Corrected array']
        for i,x in enumerate([297,800,1303]):
            if view==5 and i==1:
                phase_circle(d,m,k,x,480)
            elif view==3 and i==1:
                uv_plot(img,m.uv[:k],(x,485),406,PAIR) if k else None
            else:
                mode = -1 if i==0 else (0 if view==3 else i-1)
                if view==5: mode = 1 if i==0 else 2
                img.paste(self.image(k,440,mode),(x-220,265))
                corner(d,x,485,220,LINE)
            col = GOLD if (view==4 and i==2) or (view==5 and i==0) else WHITE if (i==0 or (view==5 and i==1)) else MINT
            text(d,x,740,captions[i],22,col,'bold','mm')
        legend(d,52,829,'Image width','3 arcsec')
        legend(d,321,829,'Exposures',f'{k} / 80')
        if view==3:
            legend(d,608,829,'True radius',f'{ins.THETA/ins.ARC:.4f} arcsec')
            good = k and np.isfinite(m.radius[k-1])
            legend(d,898,829,'Fitted radius',f'{m.radius[k-1]:.4f} arcsec' if good else '—',MINT)
            legend(d,1228,829,'Map scale','−0.06 to 0.085 Jy/beam')
        elif view==5:
            for j in (1,2):
                legend(d,665+430*(j-1),829,['Before correction','After correction'][j-1],
                       f'{100*m.coherence[j,k-1]:.1f}% coherent' if k else '—',MINT if j==2 else GOLD)
        else:
            for j in [0,1]:
                legend(d,665+430*j,829,f'Phase coherence   /   {[50,500][j]} µm',f'{100*m.coherence[j,k-1]:.1f}%' if k else '—',MINT if not j else GOLD)
        return img

    def draw(self,view,t):
        t = float(np.clip(t,0,self.m.duration))
        k = int(t//D.DT)
        if view>=3: return self.science(t,k,view)
        origin,p = self.m.state(t)
        return (self.orbit,self.formation,self.tracking)[view](t,origin,p,k)



def phase_circle(d,m,k,x,y):
    for r in (125,168):
        d.ellipse((x-r,y-r,x+r,y+r),outline=LINE,width=2)
    d.line((x-192,y,x+192,y),fill=LINE)
    d.line((x,y-192,x,y+192),fill=LINE)
    text(d,x+209,y,'0°',15,GRAY,'mono')
    text(d,x-205,y,'180°',15,GRAY,'mono','rm')
    if not k: return
    for j,r,col in [(1,168,GOLD),(2,125,MINT)]:
        phase = m.phase[j,k-1]
        for val in phase:
            a,b = x+r*val.real,y-r*val.imag
            d.ellipse((a-4,b-4,a+4,b+4),fill=col)
        d.line((x,y,x+r*phase.mean().real,y-r*phase.mean().imag),fill=col,width=3)
    text(d,x,y+207,'28 pairs  /  latest exposure',16,GRAY,'mono','mm')


def tour(seconds):
    """Continuous mission time, variable playback speed, five cameras."""
    marks = [0,7,17,24,33,40,48,52]
    view = [0,1,2,3,4,5,5,5][max(0,np.searchsorted(marks,seconds,side='right')-1)]
    return view,np.interp(seconds,marks,[0,900,3300,4500,5580,6300,7200,7200])


def movie(v,path,fps=20):
    output = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo',
        '-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(fps),'-i','-',
        '-c:v','libx264','-threads','4','-crf','19','-preset','fast','-pix_fmt','yuv420p',
        '-movflags','+faststart',path],stdin=subprocess.PIPE)
    try:
        prev = None
        for j in range(52*fps):
            camera,t = tour(j/fps)
            state = (camera,t if camera<3 else int(t))
            if state!=prev:
                frame = v.draw(camera,t)
                prev = state
            if j%fps==0 and j%(fps*5)==0:
                print(j/fps,'s',VIEWS[camera],int(t),flush=True)
            output.stdin.write(frame.tobytes())
    finally:
        output.stdin.close()
        if output.wait(): raise RuntimeError('Video encoder failed')


def snapshots(v):
    for j,t in enumerate([180,2650,4380,6480,7200,7200]):
        v.draw(j,t).save(f'runs/render/view{j+1}.png')


def cli():
    p = argparse.ArgumentParser()
    p.add_argument('--model',default='survey11')
    p.add_argument('--seed',type=int,default=40000)
    p.add_argument('--movie')
    p.add_argument('--export')
    p.add_argument('--frames',action='store_true')
    args = p.parse_args()
    Path('runs/render').mkdir(parents=True,exist_ok=True)
    v = Viewer(Mission(args.model,args.seed))
    if args.export: v.m.export(args.export)
    if args.frames: snapshots(v)
    if args.movie: movie(v,args.movie)
    if not (args.movie or args.export or args.frames):
        from console import launch
        launch(v)


if __name__=='__main__':
    cli()

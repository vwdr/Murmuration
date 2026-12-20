"""Orbital replay with sparse instrument annotations."""
import argparse
import subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw
from scenery import W,H,Camera,WHITE,GRAY,space,earth,text,unit
from spacecraft import fleet
from mission import Mission
import dynamics as D
import instrument as ins

VIEWS = ['Earth orbit','Formation','Tracking camera','Aperture synthesis','Phase comparison','Calibration']
PAIR = 2
INK = '#040811'
RULE = '#474747'


def stamp(d,t,left,detail='',right=''):
    """Keep all status type below the image area, with no permanent masthead."""
    text(d,56,818,left,26,WHITE)
    if detail: text(d,56,859,detail,17,GRAY,'mono')
    text(d,1544,818,f'{int(t//3600):02}:{int(t//60)%60:02}:{int(t)%60:02} MET',19,WHITE,'mono','rm')
    if right: text(d,1544,859,right,17,GRAY,'mono','rm')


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
    d = ImageDraw.Draw(img)
    for z in [-1,1]:
        d.line((x,y,x+z*size/2,y),fill=RULE)
        d.line((x,y,x,y+z*size/2),fill=RULE)
    for tick in (-1,-.5,.5,1):
        dx = size*tick/2.5
        d.line((x+dx,y-5,x+dx,y+5),fill=GRAY)
        d.line((x-5,y+dx,x+5,y+dx),fill=GRAY)
    text(d,x+size/2-12,y+22,'u',16,GRAY,'mono')
    text(d,x+12,y-size/2+6,'v',16,GRAY,'mono')
    if not len(uv): return
    for sign in (-1,1):
        a = uv*np.array([1,-1])*sign*size/(2*1.25e6)+xy
        for u,v in a[:-1].reshape(-1,2):
            d.point((u,v),fill='#bcbcbc')
        for u,v in a[-1]:
            d.ellipse((u-1.8,v-1.8,u+1.8,v+1.8),fill=WHITE)
        if role is not None:
            u,v = a[-1,role]
            d.ellipse((u-8,v-8,u+8,v+8),outline=WHITE,width=1)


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
        azi = a+.28+.078*np.sin(u*15)+self.yaw
        h = .18+.105*np.sin(u*21)+self.elevation
        axis = np.array([np.cos(azi)*np.cos(h),np.sin(azi)*np.cos(h),np.sin(h)])
        # Second pass moves around the reflector while the boresight stays inertial.
        if view==0:
            theta = np.exp(-((u-.73)/.087)**2)
            h += .72*theta
            axis = np.array([np.cos(azi)*np.cos(h),np.sin(azi)*np.cos(h),np.sin(h)])
        cam = Camera(p[i]+axis*(18.9/self.zoom),p[i],2110,(633,449),bank=-.103)
        if view==0: return cam,p[[i]],1.
        if view==2:
            f = min(57000,56*np.linalg.norm(p[3]-p[0]))*self.zoom
            return Camera(p[0],p[3],f,(517,437),bank=.21),p[[3]],1.
        a = self.yaw+.26+t/self.m.duration*1.07
        e = np.clip(1.04+self.elevation,.12,1.54)
        r = np.max(np.linalg.norm(p,axis=-1))
        eye = np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])*r*5.35/self.zoom
        cam = Camera(eye,np.zeros(3),1570,(522,405))
        return cam,p,16.

    def orbit(self,t,origin,p,k):
        cam,centers,scale = self.camera(0,t,origin,p)
        img = space(cam)
        earth(img,cam,origin)
        img = fleet(img,cam,centers,detail=True)
        i = self.follow
        stamp(ImageDraw.Draw(img),t,f'M{1+i:02}',
              f'{(np.linalg.norm(origin+p[i])-D.RE)/1000:,.1f} km altitude',
              f'{np.linalg.norm(self.m.spline(t,1)[i])/1000:.3f} km/s    {np.linalg.norm(self.m.commands[min(k,D.STEPS-1),i])*D.THRUST*1000:.2f} mN' if k<D.STEPS else '')
        return img

    def formation(self,t,origin,p,k):
        cam,centers,scale = self.camera(1,t,origin,p)
        img = space(cam)
        img.paste(INK,(952,0,W,H))
        nodes,_ = cam.project(p)
        d = ImageDraw.Draw(img)
        if self.links:
            for i,j in self.m.pairs:
                d.line([tuple(nodes[i]),tuple(nodes[j])],fill='#284263')
            d.line([tuple(nodes[0]),tuple(nodes[3])],fill="#ffd397",width=2)
        a = self.m.spline(np.linspace(max(0,t-1350),t,28))
        trail = cam.project(a-a.mean(1,keepdims=True))[0]
        for i in range(D.N):
            d.line([tuple(pt) for pt in trail[:,i]],fill="#82b3ea",width=2)
        img = fleet(img,cam,p,scale)
        d = ImageDraw.Draw(img)
        for i,(x,y) in enumerate(nodes):
            text(d,x,y-29,f'M{i+1:02}',16,WHITE if i in [0,3] else GRAY,'mono','mm')
        uv_plot(img,self.m.uv[:k],(1250,393),534,PAIR)
        text(d,1250,705,'u, v   (Mλ)',19,WHITE,'regular','mm')
        text(d,1250,740,'0.5 Mλ / div',15,GRAY,'mono','mm')
        gap = p[3]-p[0]
        stamp(d,t,'M01 – M04     Projected baseline',
              f'{np.linalg.norm(gap[:2]):.1f} m     Vehicles ×16',
              f'{28*k:,} visibilities')
        return img

    def tracking(self,t,origin,p,k):
        gap = p[3]-p[0]
        cam,centers,scale = self.camera(2,t,origin,p)
        img = fleet(space(cam),cam,centers,detail=True)
        d = ImageDraw.Draw(img)
        times = np.linspace(0,t,160)
        history = self.m.spline(times)
        values = (history[:,0,2]-history[:,3,2])*1e9/ins.C
        text(d,935,243,'Δt   M04 − M01',22)
        text(d,935,299,f'{values[-1]:+.2f} ns',35,WHITE,'mono')
        # Fixed vertical span derived from the physical array geometry.
        lim = max(300,100*np.ceil(max(abs(self.m.delay[:,PAIR]))*1e7))
        for val in (-lim,0,lim):
            y = 508-val*143/lim
            d.line((936,y,1436,y),fill=RULE)
            text(d,1451,y,f'{val:g}',15,GRAY,'mono')
        xx = 936+500*times/self.m.duration
        yy = 508-143*values/lim
        d.line(list(zip(xx,yy)),fill=WHITE,width=2)
        x,y = xx[-1],yy[-1]
        d.ellipse((x-4,y-4,x+4,y+4),fill=WHITE)
        for j in range(3):
            text(d,936+j*250,677,f'{j*60} min',15,GRAY,'mono','mm')
        stamp(d,t,'M01 / M04',f'Range {np.linalg.norm(gap):.1f} m',
              f'FOV {np.degrees(2*np.arctan(W/2/cam.focal)):.2f}°')
        return img

    def science(self,t,k,view):
        m = self.m
        img = Image.new('RGB',(W,H),INK)
        d = ImageDraw.Draw(img)
        if view==3:
            modes = [-1,0]
            names = ['Input sky','Dirty image']
            label = 'Einstein ring'
            val = f'{m.radius[k-1]:.4f} arcsec' if k and np.isfinite(m.radius[k-1]) else 'pending'
            detail = f'Model {ins.THETA/ins.ARC:.4f} arcsec     Fit {val}'
        elif view==4:
            modes = [0,1]
            names = ['50 µm path error','500 µm path error']
            label = 'Coherence'
            detail = ''
        else:
            modes = [1,2]
            names = ['Before calibration','After calibration']
            label = 'Reference   0.20 Jy'
            detail = ''
        for x,name,mode in zip([446,1154],names,modes):
            img.paste(self.image(k,612,mode),(x-306,91))
            text(d,x-306,740,name,21)
            if view==3:
                d.line((x+200,732,x+302,732),fill=WHITE,width=2)
                text(d,x+302,756,'0.5 arcsec',14,GRAY,'mono','rm')
            elif k:
                text(d,x+306,740,f'{m.coherence[mode,k-1]*100:.1f}% coherent',17,GRAY,'mono','rm')
        stamp(d,t,label,detail,f'{k} × 90 s     1.3 mm')
        return img

    def draw(self,view,t):
        t = float(np.clip(t,0,self.m.duration))
        k = int(t//D.DT)
        if view>=3: return self.science(t,k,view)
        origin,p = self.m.state(t)
        return (self.orbit,self.formation,self.tracking)[view](t,origin,p,k)


def tour(seconds):
    """Continuous mission time, variable playback speed, six cameras."""
    from mission import auto_camera
    marks = [0,9,20,28,33,40,44,48,52]
    t = np.interp(seconds,marks,[0,900,3300,4500,5100,6030,6480,7200,7200])
    return auto_camera(t),t


def movie(v,path,fps=30):
    output = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo',
        '-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(fps),'-i','-',
        '-c:v','libx264','-threads','4','-crf','16','-preset','fast','-pix_fmt','yuv420p',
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

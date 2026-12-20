"""Perspective camera, procedural stars and analytic reference sphere. No downloaded assets."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path

W,H = 1600,900
WHITE = '#f3f6fb'
MINT = '#83eedb'
GOLD = '#ffbc81'
GRAY = '#aabbd0'
MONO = '/System/Library/Fonts/Menlo.ttc'
SANS = '/System/Library/Fonts/Avenir Next.ttc'


@lru_cache(None)
def font(size,style='regular'):
    from matplotlib.font_manager import findfont
    path = MONO if style=='mono' else SANS
    if Path(path).exists():
        return ImageFont.truetype(path,size,index={'regular':5,'bold':2,'mono':0,'thin':7}[style])
    return ImageFont.truetype(findfont('DejaVu Sans Mono' if style=='mono' else 'DejaVu Sans'),size)


def text(d,x,y,s,size=20,c=WHITE,style='regular',anchor='lm'):
    d.text((x,y),str(s),fill=c,font=font(size,style),anchor=anchor)


def unit(a):
    return np.asarray(a)/np.linalg.norm(a)


class Camera:
    def __init__(self,pos,target,focal,center=(800,450),up=(0,0,1),bank=0.):
        self.eye = np.asarray(pos)
        f = unit(np.asarray(target)-pos)
        right = unit(np.cross(f,up))
        down = np.cross(f,right)
        c,s = np.cos(bank),np.sin(bank)
        self.axes = np.array([right*c+down*s,down*c-right*s,f])
        self.focal,self.center = focal,np.array(center)

    def project(self,p,star=False):
        a = (p if star else p-self.eye)@self.axes.T
        z = a[...,2]
        return self.center+self.focal*a[...,:2]/np.maximum(z[...,None],.001),z


def stars():
    g = np.random.default_rng(901)
    p = g.normal(size=(78000,3))
    p /= np.linalg.norm(p,axis=1)[:,None]
    return p,g.random(len(p))**7, g.uniform(-1.,1.,len(p))


STARS,BRIGHT,TINT = stars()


def space(cam):
    img = Image.new('RGB',(W,H),(3,7,15))
    a = STARS@cam.axes[2]
    ids = np.flatnonzero(a>cam.focal/np.hypot(cam.focal,1540))
    uv,z = cam.project(STARS[ids],True)
    mask = (uv[:,0]>0)&(uv[:,0]<W)&(uv[:,1]>0)&(uv[:,1]<H)
    pixels = uv[mask]
    ids = ids[mask]
    brightness = 26+BRIGHT[ids]*177
    colors = np.clip(brightness[:,None]*np.stack([.87+.2*TINT[ids],.96+TINT[ids]*.04,1.12-.2*TINT[ids]],1),0,255).astype('uint8')
    a = np.asarray(img).copy()
    x,y = pixels.astype(int).T
    a[y,x] = colors
    d = Image.fromarray(a)
    draw = ImageDraw.Draw(d)
    for j in np.flatnonzero(BRIGHT[ids]>.90):
        x,y = pixels[j]
        draw.ellipse((x-.85,y-.85,x+.85,y+.85),fill=tuple(colors[j]))
        if BRIGHT[ids[j]]>.985:
            draw.line((x-4,y,x+4,y),fill='#56617a')
            draw.line((x,y-3,x,y+3),fill='#64768e')
            draw.point((x,y),fill='white')
    return d


@lru_cache(maxsize=4)
def planet(radius,light):
    """Sphere shading with procedural ocean, turbulent clouds and limb scattering."""
    g = np.random.default_rng(110)
    n = radius+int(.13*radius)+4
    v,u = np.mgrid[-n:n,-n:n].astype('f')/radius
    r = np.hypot(u,v)
    z = np.sqrt((1-r*r).clip(0))
    def noise(freq,x,y):
        grid = g.standard_normal((160,160)).astype('f')
        return map_coordinates(grid,[(y+.5*z)*freq,(x+.18*z)*freq],mode='grid-wrap',order=1)
    x = u+.085*noise(3.,u,v)+.025*noise(8.,u,v)
    y = v+.074*noise(2.,u,v)+.024*noise(8.,u,v)
    # Shear cloud bands, then twist near two idealized weather systems.
    for cx,cy in [(-.29,-.42),(.39,.33)]:
        dx,dy = x-cx,y-cy
        a = 4*np.exp(-12*(dx*dx+dy*dy))
        x,y = cx+dx*np.cos(a)-dy*np.sin(a),cy+dx*np.sin(a)+dy*np.cos(a)
    fractal = sum(noise(3*2**i,x,y*1.7)*(.81**i) for i in range(9))
    cloud = np.clip((fractal-.25)*.44,0,1)
    surface = np.clip(.3*noise(3,u,v)+.16*noise(7,u,v)+.08*noise(20,u,v)-.32,0,1)
    sun = unit(light)
    mu = u*sun[0]+v*sun[1]+z*sun[2]
    day = np.clip(mu+.03,0,1)**.58
    rgb = np.zeros((*r.shape,4),dtype='uint8')
    for i,(sea,land,air) in enumerate(zip([10,52,105],[115,97,43],[68,160,255])):
        albedo = sea+land*surface+cloud*(239-sea)
        col = (albedo*(day+.016)+[2,5,13][i])
        rim = np.exp(-z*5)*np.clip(mu+.5,0,1)
        col += air*(.18+.72*rim)*day
        col += air*np.exp(-abs(r-1)*105)*np.clip(mu+.45,0,1)
        col = np.where(r<=1,col,air*1.4*np.exp(-(r-1).clip(0)*68)*np.clip(mu+.45,0,1))
        rgb[:,:,i] = np.clip(col,0,255)
    rgb[:,:,3] = np.where(r<=1,255,255*np.exp(-(r-1).clip(0)*28))
    return Image.fromarray(rgb)


def earth(img,cam,origin):
    direction = -origin-cam.eye
    p,z = cam.project(-origin)
    if z<=0: return
    radius = int(cam.focal*6378137./np.sqrt(np.dot(direction,direction)-6378137.**2))
    if p[0]+radius<0 or p[0]-radius>W or p[1]+radius<0 or p[1]-radius>H: return
    body = planet(radius,(-.72,-.48,-.16))
    img.paste(body,(int(p[0]-body.width/2),int(p[1]-body.height/2)),body)

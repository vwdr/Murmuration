"""World-space 3D concept model. Antenna boresight is +Z, panel span is along Y."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scenery import unit,W,H

DARK = (38,51,68)
GOLD = (229,152,53)
ALLOY = (169,187,202)
FOIL = (242,197,98)
PANEL = (32,74,153)


@lru_cache(None)
def geometry(detail):
    verts,colors = [],[]
    g = np.random.default_rng(23)
    def quad(a,b,c,d,col):
        verts.extend([[a,b,c],[c,d,a]])
        colors.extend([col,col])

    def rod(a,b,r,color,n=8):
        a,b = np.array(a),np.array(b)
        w = unit(b-a)
        u = unit(np.cross(w,[1,0,0] if abs(w[0])<.9 else [0,1,0]))
        v = np.cross(w,u)
        ring = [r*(u*np.cos(theta)+v*np.sin(theta)) for theta in np.arange(n)*2*np.pi/n]
        for i,j in zip(ring,ring[1:]+ring[:1]):
            quad(a+i,a+j,b+j,b+i,color)
            quad(b+i,b+j,b,b,color)
            quad(a+i,a+j,a,a,color)

    def box(center,extent,col):
        c = np.array(center)
        v = np.diag(extent)*.5
        for i in range(3):
            a,b = v[i-1],v[i-2]
            for s in (-1,1):
                x = c+s*v[i]
                quad(x-a-b,x+a-b,x+a+b,x-a+b,col)
    # Octagonal instrument bus with radiator panels and foil-covered avionics.
    rod([0,0,-1.29],[0,0,-.3],.69,GOLD,8)
    for z in (-1.31,-1.18,-.38,-.29):
        rod([0,0,z],[0,0,z+.055],.727,ALLOY,8)
    rod([0,0,-.3],[0,0,.075],.42,DARK,12)
    for s in (-1,1):
        box([s*.654,0,-.8],[.119,.51,.62],DARK)
        if detail:
            for j in range(11):
                box([s*.718,0,-1.06+j*.051],[.03,.48,.028],ALLOY)
            for t in (-1,1):
                box([s*.48,t*.475,-.83],[.25,.21,.46],FOIL)
                rod([s*.48,t*.475,-1.45],[s*.48,t*.475,-1.14],.085,DARK)
                rod([s*.48,t*.475,-1.49],[s*.48,t*.475,-1.41],.105,ALLOY)
        rod([0,s*.55,-.75],[0,s*4.52,-.75],.075,ALLOY,6)
        rod([0,s*.78,-.75],[0,s*.99,-.75],.18,GOLD)
        for j in range(3):
            y = s*(1.64+1.13*j)
            box([0,y,-.75],[.06,1.1,1.48],ALLOY)
            for side in (-1,1):
                box([side*.034,y,-.75],[.009,1.054,1.43],(13,27,53))
                if detail:
                    for i in range(6):
                        for k in range(8):
                            x = side*.043
                            a = y+(i-2.5)*.173
                            b = -.75+(k-3.5)*.176
                            col = np.array(PANEL)*g.uniform(.70,1.22)
                            quad([x,a-.082,b-.083],[x,a+.082,b-.083],
                                 [x,a+.082,b+.083],[x,a-.082,b+.083],col)
                    for k in (-1,0,1):
                        box([side*.048,y+k*.346,-.75],[.004,.009,1.42],FOIL)
    # Three-meter paraboloid with 1.55 m focal length, panel gaps and support truss.
    n = 80 if detail else 16
    nr = 14 if detail else 3
    def point(r,t):
        return [r*np.cos(t),r*np.sin(t),r*r/6.2]
    for i in range(n):
        a,b = np.array([i,i+1])*2*np.pi/n
        for j in range(nr):
            r0 = .09+1.41*j/nr
            r1 = .09+1.41*(j+1)/nr
            color = np.array([231,206,154])*g.uniform(.91,1.035)
            quad(point(r0,a),point(r1,a),point(r1,b),point(r0,b),color)
        p,q = point(1.5,a),point(1.5,b)
        quad(p,q,np.array(q)-[0,0,.08],np.array(p)-[0,0,.08],GOLD)
        if detail and i%5==0:
            for j in range(nr):
                rod(point(1.5*j/nr,a),point(1.5*(j+1)/nr,a),.006,DARK,3)
            rod(point(1.5,a),[0,0,-.25],.018,ALLOY,4)
    for t in np.arange(3)*2*np.pi/3:
        rod(point(1.42,t),[0,0,1.55],.026,DARK,6)
        if detail:
            rod(point(1.42,t+.22),[0,0,1.55],.012,ALLOY,4)
    rod([0,0,1.44],[0,0,1.66],.128,DARK,10)
    rod([0,0,1.57],[0,0,1.63],.14,GOLD,10)
    p = np.array(verts)
    normals = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
    good = np.linalg.norm(normals,axis=1)>1e-9
    normals = normals[good]
    normals /= np.linalg.norm(normals,axis=1,keepdims=True)
    return p[good],normals,np.array(colors)[good]


@lru_cache(None)
def raster():
    path = Path('runs/render/raster.dylib')
    if not path.exists(): return None
    lib = ct.CDLL(str(path.resolve())).triangles
    lib.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]
    lib.restype = None
    return lib


def fleet(img,cam,points,scale=1.,detail=False,*,body_to_inertial=None):
    """Project body meshes at inertial centers in m, optionally applying attitude matrices."""
    vertices,normals,col = geometry(detail)
    if body_to_inertial is None:
        body_to_inertial = np.broadcast_to(np.eye(3),(len(points),3,3))
    allp,allc = [],[]
    for center,rotation in zip(points,body_to_inertial,strict=True):
        p,n = vertices@rotation.T,normals@rotation.T
        view = unit(cam.eye-center)
        normal = np.where((n@view)[:,None]<0,-n,n)
        sun = unit([.64,-.36,.84])
        light = .24+.74*np.clip(normal@sun,0,1)
        spec = np.maximum(0,normal@unit(view+sun))**52
        colors = np.clip(col*light[:,None]+spec[:,None]*135+[0,3,9],0,255)
        xy,z = cam.project(center+p*scale)
        allp.append(np.concatenate((xy,z[:,:,None]),axis=-1))
        allc.append(colors)
    pp = np.ascontiguousarray(np.concatenate(allp),dtype=np.float32)
    cc = np.ascontiguousarray(np.concatenate(allc),dtype=np.uint8)
    fun = raster()
    if fun is None:
        d = ImageDraw.Draw(img)
        for i in np.argsort(pp[:,:,2].mean(1))[::-1]:
            if pp[i,:,2].min()>0:
                d.polygon(pp[i,:,:2].flatten().tolist(),fill=tuple(cc[i]))
        return img
    rgb = np.array(img)
    depth = np.zeros((H,W),np.float32)
    fun(rgb.ctypes.data,depth.ctypes.data,W,H,pp.ctypes.data,cc.ctypes.data,len(pp))
    return Image.fromarray(rgb)

"""Check projected bounds of every model at each exposure in the default cameras."""
import numpy as np
from mission import Mission
from spacecraft import geometry
from flight import Viewer

m = Mission()
v = Viewer(m)
for j in range(3):
    bounds=[]
    for t in m.times:
        origin,p = m.state(t)
        cam,centers,scale = v.camera(j,t,origin,p)
        pts = geometry(j!=1)[0].reshape(-1,3)*scale
        xy,z = cam.project(centers[:,None,:]+pts)
        assert np.all(z>0)
        bounds.append([*xy.min((0,1)),*xy.max((0,1))])
    left,top = np.min(bounds,0)[:2]
    right,bottom = np.max(bounds,0)[2:]
    print('camera',j+1,'left top right bottom',np.round([left,top,right,bottom]))
    assert left>5 and top>88 and right<[1590,1070,921][j] and bottom<792

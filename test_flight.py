import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from calibration import synchronize
from mission import Mission
from flight import Viewer,tour
from console import Player
import dynamics as D
import instrument as ins


class FlightChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Mission()

    def test_hermite(self):
        m = self.m
        np.testing.assert_allclose(m.spline(m.times),m.y[:,:,:3],atol=1e-7)
        np.testing.assert_allclose(m.spline(m.times,1),m.y[:,:,3:6],atol=1e-8)
        np.testing.assert_allclose(m.b[:,:,2]/ins.C,m.delay)
        np.testing.assert_allclose(m.uv*ins.WAVE,m.b[:,:,:2])

    def test_phase_solver(self):
        rng = np.random.default_rng(34)
        g = np.exp(1j*rng.uniform(-np.pi,np.pi,(100,8)))
        pairs = g[:,D.I]*g[:,D.J].conj()
        np.testing.assert_allclose(synchronize(.2*pairs),pairs,atol=1e-12)
        with self.assertRaises(ValueError):
            synchronize(np.zeros(28))

    def test_same_data(self):
        m = self.m
        np.testing.assert_allclose(abs(m.vis[2]),abs(m.vis[1]),atol=1e-11)
        self.assertGreater(m.coherence[2,-1],m.coherence[1,-1])
        self.assertLess(abs(m.radius[-1]-ins.THETA/ins.ARC),.01)
        self.assertTrue(np.all(np.isfinite(m.image(80,2))))

    def test_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'mission.json'
            self.m.export(path)
            data = json.loads(path.read_text())
            self.assertEqual(len(data['frames']),81)
            self.assertNotIn('exposure',data['frames'][0])
            self.assertNotIn('thrust_N',data['frames'][-1])
            for k,f in enumerate(data['frames']):
                xyz = np.array(f['origin_m'])+np.array(f['offset_m'])
                np.testing.assert_allclose(xyz,self.m.y[k,:,:3],rtol=0,atol=1e-7)
                if k:
                    z = np.array(f['exposure']['visibility_jy'])
                    np.testing.assert_allclose(z[...,0]+1j*z[...,1],self.m.vis[:,k-1])

    def test_left_handed_export(self):
        import csv
        from transfer import export_positions
        with TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"m.json",Path(tmp)/"p.csv"
            self.m.export(a)
            export_positions(a,b)
            with b.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),81*8)
            p = np.array([[float(row[c]) for c in ('x_m','y_m','z_m')] for row in rows]).reshape(81,8,3)
            np.testing.assert_allclose(p.mean(1),0,atol=1e-7)
            np.testing.assert_allclose(p[:,D.I,1]-p[:,D.J,1],D.baselines(self.m.y)[...,2],atol=1e-7)
            np.testing.assert_allclose(D.norm(D.baselines(p)),D.norm(D.baselines(self.m.y)),atol=1e-7)

    def test_tour(self):
        timeline = [tour(i/20) for i in range(1040)]
        self.assertEqual(set(v for v,t in timeline),set(range(6)))
        self.assertTrue(np.all(np.diff([t for v,t in timeline])>=0))
        self.assertEqual(timeline[-1],(5,self.m.duration))

    def test_controls(self):
        p = Player(Viewer(self.m))
        p.key(SimpleNamespace(key=' '))
        self.assertFalse(p.playing)
        p.press(SimpleNamespace(xdata=800,ydata=794))
        p.release(None)
        self.assertEqual(p.t,3600)
        for key in '123456':
            p.key(SimpleNamespace(key=key))
            self.assertEqual(p.view,int(key)-1)
        p.command(2)
        p.press(SimpleNamespace(xdata=600,ydata=330))
        p.move(SimpleNamespace(xdata=660,ydata=460))
        p.release(None)
        self.assertAlmostEqual(p.v.yaw,.25)
        p.scroll(SimpleNamespace(step=1))
        self.assertGreater(p.v.zoom,1)
        p.key(SimpleNamespace(key='l'))
        self.assertFalse(p.v.links)
        p.command(9)
        self.assertEqual(p.v.zoom,1)
        self.assertTrue(p.v.links)
        plt.close(p.fig)


if __name__=='__main__':
    unittest.main()

import unittest
import numpy as np
import dynamics as D
from evaluate import simulate
from survey import Coverage
from radius import station_phase,coords,predict,GRID,fit
import instrument as inst


class RoundTwo(unittest.TestCase):
    def test_conjugates_and_repeats(self):
        y = D.initial([3,4])
        novelty = Coverage(2)
        first = novelty(y,y)
        self.assertTrue(np.all((first>0)&(first<=1)))
        np.testing.assert_array_equal(novelty(y[:,::-1],y[:,::-1]),[0,0])

    def test_rotation(self):
        a = D.initial([7,14])
        order = [5,1,2,4,3,6,0,7]
        u = D.rotate(a,a,550)
        np.testing.assert_allclose(D.rotate(a[:,order],a[:,order],550),u[:,order],atol=1e-8)
        self.assertLessEqual(np.max(D.norm(u)),1.+1e-12)

    def test_coupled_fit(self):
        from joint import peak, WIDTHS
        x,y = WIDTHS[:,None]-1.075,GRID[None,:]-.623
        radius,width,flag = peak((-(x*x+y*y+.3*x*y))[None])
        self.assertFalse(flag[0])
        self.assertAlmostEqual(width[0],1.075)
        self.assertAlmostEqual(radius[0],.623)
        self.assertTrue(peak(np.zeros((1,len(WIDTHS),len(GRID))))[2][0])

    def test_profile(self):
        from joint import profile
        widths = np.linspace(.7,1.35,14)
        x,y = widths[:,None]-1.075,GRID[None,:]-.623
        radius,width,flag = profile((-(x*x+(y+.15*x)**2))[None],widths)
        self.assertFalse(flag[0])
        self.assertAlmostEqual(width[0],1.075)
        self.assertAlmostEqual(radius[0],.623)
        self.assertTrue(profile(np.zeros((1,len(widths),len(GRID))),widths)[2][0])

    def test_station_closure(self):
        gain = station_phase(7,100)
        np.testing.assert_allclose(abs(gain),1.)
        # Pairs 01, 12, 02. Station terms must cancel around the triangle.
        np.testing.assert_allclose(gain[:,0]*gain[:,7]*gain[:,1].conj(),1.)
        np.testing.assert_array_equal(station_phase(7,0),np.ones_like(gain))

    def test_interpolation(self):
        x = np.array([.523,.638,.757])
        pred,flag = fit(-(GRID-x[:,None])**2)
        np.testing.assert_allclose(pred,x)
        self.assertFalse(flag.any())
        self.assertTrue(fit(GRID[None,:])[1][0])

    def test_recover_known_radius(self):
        h = simulate('rotate',[40000])[0][0]
        b = D.baselines(h)
        q = coords((b[1:]+b[:-1])*.5)
        truth = 2.5*predict(.64,q)
        scores = []
        for r in [.63,.64,.65]:
            model = predict(r,q)
            scores.append(np.vdot(model,truth).real**2/np.vdot(model,model).real)
        self.assertEqual(np.argmax(scores),1)

    def test_frequency_guard(self):
        with self.assertRaises(ValueError):
            coords(np.array([[inst.PIX*inst.WAVE/inst.FIELD,0,0]]))

    def test_seeded_encounter(self):
        for model,expected in [('scratch33',True),('survey33',False)]:
            h = simulate(model,[40020])[0][0]
            self.assertEqual(D.closest(h[:-1],h[1:]).min()<100,expected)


if __name__=='__main__':
    unittest.main()

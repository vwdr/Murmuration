import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import stari as S
from ephemeris import export


class Geometry(unittest.TestCase):
    def test_table_three(self):
        h = S.coast(S.start(),1,j2=0)
        b = np.linalg.norm(h[:,:,1,:3]-h[:,:,0,:3],axis=-1)
        np.testing.assert_allclose(b.min(0),S.LENGTHS,atol=.001)
        np.testing.assert_allclose(b.max(0),S.LENGTHS*np.sqrt(2),atol=.001)
        self.assertLess(np.abs(S.path(h)).max(),.001)

    def test_s1_against_independent_force(self):
        y = S.start([100.])[0]
        h = S.coast(y,1)
        ref = S.reference(y,np.linspace(0,S.PERIOD,len(h)))
        self.assertLess(abs(S.path(h)-S.path(ref)).max(),1e-5)

    def test_trim(self):
        y = S.start([100.])
        fixed,dv = S.trim(y)
        np.testing.assert_array_equal(fixed[:,0],y[:,0])
        np.testing.assert_array_equal(fixed[:,:,:3],y[:,:,:3])
        self.assertLess(np.linalg.norm(dv),.0002)
        err = S.path(S.coast(np.concatenate([y,fixed]))[721:])
        self.assertLess(np.linalg.norm(err[:,1]),np.linalg.norm(err[:,0]))

    def test_leo_export(self):
        h = S.coast(S.start([100.])[0],1)
        with TemporaryDirectory() as d:
            export(h,d,step=S.PERIOD/720)
            self.assertEqual(len(list(Path(d).glob('*.e'))),2)
            row = (Path(d)/'M02.e').read_text().splitlines()[-2]
            self.assertAlmostEqual(float(row.split()[0]),S.PERIOD)

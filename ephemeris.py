"""Export Earth inertial states using the published STK .e format."""
import argparse
from pathlib import Path
import numpy as np
from evaluate import simulate
import dynamics as D


def export(h,folder,epoch='20 Dec 2026 12:00:00.000',step=D.DT):
    folder = Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    for i in range(h.shape[1]):
        path = folder/f'M{i+1:02}.e'
        with path.open('w') as f:
            print('stk.v.4.3\nBEGIN Ephemeris',file=f)
            print('NumberOfEphemerisPoints',len(h),file=f)
            print('ScenarioEpoch',epoch,file=f)
            print('InterpolationMethod Lagrange\nInterpolationOrder 5',file=f)
            print('CentralBody Earth\nCoordinateSystem J2000\nEphemerisTimePosVel',file=f)
            np.savetxt(f,np.c_[np.arange(len(h))*step,h[:,i,:6]],fmt='%.15e')
            print('END Ephemeris',file=f)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--policy',default='guard-survey22')
    p.add_argument('--seed',type=int,default=60015)
    p.add_argument('--out',default='runs/guidance/stk')
    args = p.parse_args()
    export(simulate(args.policy,[args.seed])[0][0],args.out)

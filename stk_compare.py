"""Earth-centered J2000 coast comparison, with no interpolation or frame fitting."""
import argparse
from pathlib import Path
import numpy as np
import dynamics as D
from orbit_check import independent

ROOT = Path('evidence/aperture')
HEADER = 'met_sec,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s'
TIME_TOL_SEC, POSITION_TOL_M, SPEED_TOL_M_S = 1e-6, .01, 1e-5
INCLINATION_RAD = np.deg2rad(28.5)


def coast(j2):
    """Two-hour inclined coast from a fixed Cartesian state, SI."""
    speed_m_s = np.sqrt(D.MU/D.R0)
    orbit = np.array([D.R0,0.,0.,0.,speed_m_s*np.cos(INCLINATION_RAD),
                      speed_m_s*np.sin(INCLINATION_RAD),D.MASS])
    path = [orbit]
    for _ in range(D.STEPS):
        path.append(D.propagate(path[-1],np.zeros(3),j2=j2))
    return np.column_stack([np.arange(D.STEPS+1)*D.DT,np.array(path)[:,:6]])


def compare(reference,external):
    """Require simultaneous samples in the specified epoch, frame and SI units."""
    if external.shape!=reference.shape or not np.isfinite(external).all():
        raise ValueError('Expected one finite state per epoch')
    residual = external-reference
    if np.abs(residual[:,0]).max()>TIME_TOL_SEC:
        raise ValueError('Epoch mismatch')
    peak_m = np.linalg.norm(residual[:,1:4],axis=1).max()
    peak_m_s = np.linalg.norm(residual[:,4:],axis=1).max()
    if peak_m>POSITION_TOL_M or peak_m_s>SPEED_TOL_M_S:
        raise ArithmeticError(f'Coast discrepancy {peak_m:g} m, {peak_m_s:g} m/s')
    print('Peak position (m)',peak_m,'peak velocity (m/s)',peak_m_s)


def check():
    two_body = coast(0.)
    phase = np.sqrt(D.MU/D.R0**3)*two_body[:,0,None]
    radius_m,velocity_m_s = two_body[0,1:4],two_body[0,4:]
    rate_rad_s = np.sqrt(D.MU/D.R0**3)
    exact = np.column_stack([two_body[:,0],radius_m*np.cos(phase)+velocity_m_s*np.sin(phase)/rate_rad_s,
                             velocity_m_s*np.cos(phase)-radius_m*np.sin(phase)*rate_rad_s])
    print('Analytic circular two-body orbit')
    compare(two_body,exact)
    oblate = coast(D.J2)
    initial = np.r_[oblate[0,1:],D.MASS].reshape(1,1,7)
    path = independent(initial,np.zeros((1,D.STEPS,1,3)))[0,:,0,:6]
    print('Independent J2 DOP853')
    compare(oblate,np.column_stack([oblate[:,0],path]))
    for name,orbit in [('two_body',two_body),('j2',oblate)]:
        np.savetxt(ROOT/f'{name}.csv',orbit,header=HEADER,comments='',delimiter=',',fmt='%.16g')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--external',type=Path)
    parser.add_argument('--gravity',choices=['two_body','j2'],default='two_body')
    args = parser.parse_args()
    if args.external:
        with args.external.open() as stream:
            if stream.readline().strip()!=HEADER:
                raise ValueError('Expected '+HEADER)
            compare(coast(D.J2 if args.gravity=='j2' else 0.),np.loadtxt(stream,delimiter=','))
    else:
        check()

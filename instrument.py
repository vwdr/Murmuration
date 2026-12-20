"""Point lens, narrow-field visibilities and naturally weighted dirty map."""
import numpy as np
from scipy.ndimage import map_coordinates
from dynamics import baselines, DT

G, C, PC = 6.67430e-11, 299792458., 3.08567758149e16
ARC = np.pi/(180*3600)
WAVE, BAND, SEFD, EFF = .0013, 2e9, 25000., .88
PIX, PAD, FIELD = 224, 4, 8*ARC
DX = FIELD/PIX
THETA = np.sqrt(4*1.1e11*1.98847e30*G/C**2 * .85/(1.1*1.7*1e9*PC))
SIGMA = SEFD/(EFF*np.sqrt(2*BAND*DT))


def lens(theta=THETA, width_scale=1.):
    # Back-project each image pixel and preserve surface brightness.
    x = (np.arange(PIX)-PIX//2)*DX
    a,b = np.meshgrid(x,x)
    scale = 1-theta**2/np.maximum(a*a+b*b,1e-35)
    source = np.exp(-.5*(((a*scale-.06*ARC)/(.12*ARC*width_scale))**2 +
                          ((b*scale+.025*ARC)/(.09*ARC*width_scale))**2))
    source[PIX//2,PIX//2] = 0.
    return source/source.sum()  # nominal integrated lensed flux 1 Jy


def fft(a):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a)))


def observe(history, seed):
    """Project to u,v; assume perfect delay tracking and coherence per integration."""
    sky = lens()
    n = PIX*PAD
    lo = (n-PIX)//2
    spec = fft(np.pad(sky,lo))
    b = baselines(history)
    uv = (b[1:,:,:2]+b[:-1,:,:2])/(2*WAVE)
    coords = uv[...,::-1]*FIELD*PAD+n//2
    if np.any((coords<1)|(coords>=n-1)):
        raise ValueError('Baseline exceeds image Nyquist limit; increase PIX')
    signal = map_coordinates(spec, coords.transpose(2,0,1), order=1)
    rng = np.random.default_rng(seed)
    vis = signal+SIGMA*(rng.normal(size=signal.shape)+1j*rng.normal(size=signal.shape))
    return sky, uv, vis


def dirty(uv, vis):
    """Adjoint of bilinear degridding, with Hermitian completion and unit peak PSF."""
    n = PIX*PAD
    start = (n-PIX)//2
    grid = np.zeros((n,n),complex)
    pos = uv.reshape(-1,2)*FIELD*PAD+n//2
    ij = np.floor(pos).astype(int)
    dx,dy = (pos-ij).T
    for i,wx in enumerate([1-dx,dx]):
        for j,wy in enumerate([1-dy,dy]):
            x,y = ij[:,0]+i,ij[:,1]+j
            val = vis.ravel()*wx*wy
            np.add.at(grid,(y,x),val)
            np.add.at(grid,((-y)%n,(-x)%n),val.conj())
    image = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(grid))).real*n*n/(2*vis.size)
    return image[start:start+PIX,start:start+PIX]

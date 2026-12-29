"""Predict whether two microphones can tell one speaker from two in an echoing room.

Image-source model of a 4.5 x 5 x 2.6 m room, 8 kHz, 48 ms blocks, 64 blocks, 15 dB SNR.
Reflected paths are scaled by DIRECTIVITY because the speakers face the microphones.
Run: python acoustic_room.py     Needs numpy and matplotlib. Writes acoustic_room.csv.
"""
import csv, itertools
import numpy as np

C, F0, FS, BLOCK = 343., 8000., 48000, 2304
BLOCKS, OSC, SNR_DB = 64, 8, 15.
ROOM = np.array([4.5, 5., 2.6])
ORDER, DIRECTIVITY, MAX_LAG_S = 6, .5, .6
GAP_M, DIST_M = (.16, .20), (.9, 1.1)
VIEWS = [('vertical', .11), ('horizontal', .03), ('horizontal', .06),
         ('horizontal', .11), ('horizontal', .15), ('horizontal', .20)]
ROOMS = {'No echoes': 0., 'Furnished room': .75, 'Bare room': .85}
THRESHOLD = .60          # set after separate exploratory runs, then held fixed for these seeds
N = 400

_n = np.array(list(itertools.product(range(-ORDER, ORDER+1), repeat=3)))
_p = np.array(list(itertools.product((0, 1), repeat=3)))
_n, _p = np.repeat(_n, 8, 0), np.tile(_p, (len(_n), 1))
_k = (abs(_n-_p)+abs(_n)).sum(1)
_n, _p, _k = (a[_k <= 2*ORDER] for a in (_n, _p, _k))


def response(src, mic, beta):
    d = np.linalg.norm((1-2*_p)*src+2*_n*ROOM-mic, axis=1)
    gain = np.where(_k == 0, 1., DIRECTIVITY)*np.power(beta, _k)/d
    ts = BLOCK/OSC/FS
    lag = (d/C/ts).astype(int)
    size = int(MAX_LAG_S/ts)
    keep = lag < size
    h = np.zeros(size, complex)
    np.add.at(h, lag[keep], (gain*np.exp(-2j*np.pi*F0*d/C))[keep])
    return h


def match(rng, view, beta, two, centre, gap, dist):
    axis, spacing = view
    side = np.array([gap/2, 0, 0])
    speakers = [centre-side, centre+side]
    offset = np.array([spacing/2, 0, 0] if axis == 'horizontal' else [0, 0, spacing/2])
    mics = [centre+[0, dist, 0]-offset, centre+[0, dist, 0]+offset]
    used = speakers if two else [speakers[rng.integers(2)]]
    X = np.zeros((2, BLOCKS), complex)
    for s in used:
        hs = [response(s, m, beta) for m in mics]
        n = BLOCKS*OSC+len(hs[0])-1
        w = (rng.normal(size=n)+1j*rng.normal(size=n))/np.sqrt(2*len(used))
        for j, h in enumerate(hs):
            X[j] += np.convolve(w, h, 'valid').reshape(BLOCKS, OSC).mean(1)
    sd = np.sqrt(np.mean(abs(X)**2)*10**(-SNR_DB/10)/2)
    X = X+sd*(rng.normal(size=X.shape)+1j*rng.normal(size=X.shape))
    return abs(np.mean(X[0]*X[1].conj()))/np.sqrt(np.prod(np.mean(abs(X)**2, axis=1)))


def layout(rng):
    centre = np.array([2.25+rng.uniform(-.3, .3), 1.+rng.uniform(-.2, .4), 1.2])
    return centre, rng.uniform(*GAP_M), rng.uniform(*DIST_M)


def bids(sd=10**(-SNR_DB/20), patches=21, scenes=4000, seed=0):
    """Same score as the spacecraft: 1/2 ln det(I + H C H') after the first, vertical look."""
    rng = np.random.default_rng(seed)
    angle = np.linspace(-.13, .13, patches)
    sky = np.zeros((scenes, patches))
    for row in sky:
        half = rng.uniform(*GAP_M)/rng.uniform(*DIST_M)/2
        on = [-half, half] if rng.random() < .5 else [rng.choice([-half, half])]
        for a in on:
            row[abs(angle-a).argmin()] += 1/len(on)
    cov = np.cov(sky.T)

    def rows(view):
        phase = 2*np.pi*view[1]*angle*F0/C*(view[0] == 'horizontal')
        return np.array([np.cos(phase), np.sin(phase)])/sd
    first = rows(VIEWS[0])
    post = cov-cov@first.T@np.linalg.solve(np.eye(2)+first@cov@first.T, first@cov)
    return [.5*np.linalg.slogdet(np.eye(2)+rows(v)@post@rows(v).T)[1] for v in VIEWS]


def main():
    print('bids', {f'{a} {100*s:.0f} cm': round(g, 3) for (a, s), g in zip(VIEWS, bids())})
    out = []
    for room, beta in ROOMS.items():
        for view in VIEWS:
            one, two = [], []
            for i in range(N):
                rng = np.random.default_rng([100+i, int(100*beta), int(1000*view[1]), view[0] == 'vertical'])
                place = layout(rng)
                one.append(match(rng, view, beta, False, *place))
                two.append(match(rng, view, beta, True, *place))
            one, two = np.array(one), np.array(two)
            acc = (np.mean(one >= THRESHOLD)+np.mean(two < THRESHOLD))/2
            out.append(dict(room=room, axis=view[0], spacing_cm=100*view[1], accuracy=acc,
                            one=np.median(one), two=np.median(two),
                            correct_one=np.mean(one >= THRESHOLD), correct_two=np.mean(two < THRESHOLD)))
            print({k: round(float(v), 3) if not isinstance(v, str) else v for k, v in out[-1].items()}, flush=True)
    with open('acoustic_room.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)


if __name__ == '__main__':
    main()

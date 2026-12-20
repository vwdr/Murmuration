"""Batched Earth-centered inertial flight dynamics. All quantities in SI."""
import numpy as np

MU, RE, J2 = 3.986004418e14, 6378137., 1.08262668e-3
R0, DT, STEPS = 42164000., 90., 80
MASS, DRY, THRUST, VE = 150., 145., .012, 1500.*9.80665
N, K, RANGE = 8, 3, 1450.
SEP, KEEP = 520., 100.


def gravity(r, j2=J2):
    rr = (r*r).sum(-1, keepdims=True)
    factor = 1.5*j2*RE**2/rr
    return -MU*r/rr**1.5 * (1 + factor * (np.array([1.,1.,3.])-5*r[...,2:]**2/rr))


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def limit(u):
    return u/np.maximum(norm(u), 1.)


def propagate(y, command, dt=DT, j2=J2):
    """RK4, zero-order held inertial force. State [..., x,y,z,vx,vy,vz,m]."""
    force = THRUST*limit(command)
    scale = np.minimum(1., np.maximum(0., y[...,6:]-DRY)*VE/(dt*norm(force)+1e-30))
    force = force*scale
    flow = -norm(force)/VE
    def rhs(z):
        acc = gravity(z[...,:3], j2) + force/z[...,6:]
        return np.concatenate((z[...,3:6], acc, flow), -1)
    a = rhs(y)
    b = rhs(y+dt*a/2)
    c = rhs(y+dt*b/2)
    d = rhs(y+dt*c)
    return y+dt/6*(a+2*b+2*c+d)


def initial(seeds):
    states = []
    for seed in seeds:
        g = np.random.default_rng(seed)
        theta = np.arange(N)*2*np.pi/N + g.uniform(-.22,.22,N)
        radius = g.uniform(350,840,N)
        y = np.zeros((N,7))
        y[:,0] = R0+radius*np.cos(theta)
        y[:,1] = radius*np.sin(theta)
        y[:,2] = g.normal(0.,70,N)
        y[:,3:6] = g.normal(0.,.037,(N,3))
        y[:,4] += np.sqrt(MU/R0)
        y[:,6] = MASS
        states.append(y)
    return np.stack(states)


def edges(y):
    """Nearest visible neighbors. Zero-padded entries disclose no remote state."""
    delta = y[:,None,:,:6]-y[:,:,None,:6]
    dist = norm(delta[...,:3])[...,0] + np.eye(N)*1e10
    ids = dist.argsort(-1)[...,:K]
    rel = np.take_along_axis(delta, ids[...,None], axis=2)
    valid = np.take_along_axis(dist, ids, axis=2) < RANGE
    return rel*valid[...,None], valid


def teacher(rel, valid):
    """Nonlinear pair-potential gradient and relative velocity matching."""
    r, v = rel[...,:3], rel[...,3:]
    d = np.maximum(norm(r), 1.)
    x = d/SEP
    magnitude = 1.2*(x-1) + .14*(1-1/x**2)
    u = (magnitude*r/d + v/.085)*valid[...,None]
    return limit(u.sum(-2)/valid.sum(-1,keepdims=True).clip(1))


I,J = np.triu_indices(N,1)


def baselines(y):
    return y[...,I,:3]-y[...,J,:3]


def closest(y, z):
    """Minimum pair distance along each inter-sample chord."""
    b = baselines(y)
    db = baselines(z)-b
    t = np.clip(-(b*db).sum(-1)/(np.square(db).sum(-1)+1e-20),0,1)
    return norm(b+db*t[...,None])[...,0].min(-1)


def reward(y, z, u):
    rel, valid = edges(z)
    x = norm(rel[...,:3])[...,0].clip(1.)/SEP
    potential = .6*(x-1)**2 + .14*(x+1/x-2)
    mismatch = (norm(rel[...,3:])[...,0]/.1)**2
    local = np.where(valid, potential+.13*mismatch, 1.)
    # Sky normal is +Z. Reward angular diversity of projected baselines.
    b = baselines(z)[...,:2]/SEP
    cov = b.swapaxes(-1,-2)@b/len(I)
    diversity = np.linalg.slogdet(cov+.05*np.eye(2))[1]
    gap = closest(y,z)
    return (-local.mean((1,2)) + .055*diversity - .035*(u*u).sum(-1).mean(-1)
            - 3*np.maximum(0,1-gap/180)**2 - 4*(gap<KEEP))


def rotate(y, initial_state, t, rate=1.8e-4):
    """Centralized reference tracking, rotating initial shape about inertial +Z."""
    def center(a):
        return a-a.mean(axis=-2,keepdims=True)
    c,s = np.cos(rate*t), np.sin(rate*t)
    target = center(initial_state[...,:3]) @ np.array([[c,s,0],[-s,c,0],[0,0,1]])
    omega = np.array([0.,0.,rate])
    speed = np.cross(omega,target)
    acc = np.cross(omega,speed)-center(gravity(y[...,:3]))
    # Critical damping, 1600 s characteristic time, same actuator saturation.
    acc += (target-center(y[...,:3]))/1600**2 + 2*(speed-center(y[...,3:6]))/1600
    return limit(acc*y[...,6:]/THRUST)

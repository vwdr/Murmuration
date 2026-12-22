"""Best replies on a frozen directed graph. All payoffs are in nats."""
import numpy as np
import dynamics as D

FUEL_NAT_PER_M_S = 2.
RISK_NAT = .25
OVERLAP_NAT = .4
MIN_GAIN_NAT = .01
REGRET_TOL_NAT = 1e-10
MAX_ROUNDS = 32
IDS = np.arange(D.N)
COAST = np.zeros(D.N,dtype=int)
# Fuel price, warning-zone cost, overlap price, minimum net gain.
FULL = (FUEL_NAT_PER_M_S,RISK_NAT,OVERLAP_NAT,MIN_GAIN_NAT)
POLICIES = {'science':(0.,RISK_NAT,0.,0.),'fuel':(FUEL_NAT_PER_M_S,RISK_NAT,0.,MIN_GAIN_NAT),
            'full':FULL}


def payoffs(scores,dv,prices):
    fuel,risk,overlap,margin = prices
    edges = scores[0]-risk*scores[1]-overlap*scores[2]
    cost = fuel*dv+margin*(dv>0)
    return edges,cost


def replies(edges,cost,profile):
    """Effective utility includes a fixed activation cost for any nonzero action."""
    return edges[:,IDS,:,profile].sum(axis=0)-cost


def settle(edges,cost,sequential=False,initial=COAST):
    profile = initial.copy()
    visited = set()
    for step in range(MAX_ROUNDS):
        key = tuple(profile)
        if key in visited:
            return profile,step,'cycle'
        visited.add(key)
        scores = replies(edges,cost,profile)
        if np.max(scores.max(1)-scores[IDS,profile])<=REGRET_TOL_NAT:
            return profile,step,'fixed'
        if sequential:
            for i in IDS:
                own = replies(edges,cost,profile)[i]
                if own.max()-own[profile[i]]>REGRET_TOL_NAT:
                    profile[i] = own.argmax()
        else:
            profile = scores.argmax(1)
    return profile,MAX_ROUNDS,'limit'


def diagnostics(edges,cost,profile):
    scores = replies(edges,cost,profile)
    effective = scores[IDS,profile]
    # Exact potential games have symmetric mixed differences for every pair.
    mixed = edges-edges[:,:,:1,:]-edges[:,:,:,:1]+edges[:,:,:1,:1]
    defect = abs(mixed-mixed.transpose(1,0,3,2)).max()
    return dict(regret_nat=(scores.max(1)-effective).max(),spread_nat=np.ptp(effective),
                defect_nat=defect,local_nat=(effective-scores[:,0]).sum())

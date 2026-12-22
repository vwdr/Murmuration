"""Stress the fixed point with permuted update orders and noncoasting initial bids."""
import numpy as np
import dynamics as D
from imaging_audit import write
from utility_game import payoffs, settle, FULL, COAST, replies, IDS
from utility_local import COUNT
from utility_replay import case
from utility_report import records
from utility_releases import ROOT

TRIALS = 16


def run():
    trials,cycles = [],[]
    for record in records('games'):
        if record['policy']!='full':
            continue
        seed,layout,target = int(record['seed']),record['layout'],record['target']
        key = dict(seed=seed,layout=layout,target=target)
        scores,dv = case(seed,layout,target)[0]
        edges,cost = payoffs(scores,dv,FULL)
        sync,_,status = settle(edges,cost)
        assert status==record['status']
        if status=='cycle':
            choice = COAST.copy()
            for step in range(8):
                values = replies(edges,cost,choice)
                cycles.append(dict(**key,step=step,profile=' '.join(map(str,choice)),
                                   regret_nat=(values.max(1)-values[IDS,choice]).max()))
                choice = values.argmax(1)
        rng = np.random.default_rng([seed,1077])
        for trial in range(TRIALS):
            order = rng.permutation(D.N)
            initial = COAST if trial<TRIALS//2 else rng.integers(COUNT,size=D.N)
            profile,rounds,outcome = settle(edges[order][:,order],cost[order],True,initial[order])
            terminal = profile[order.argsort()]
            trials.append(dict(**key,trial=trial,random_start=int(trial>=TRIALS//2),
                               rounds=rounds,outcome=outcome,profile=' '.join(map(str,terminal)),
                               differs=int(np.any(terminal!=sync)),risk_events=int(np.any(scores[1])),
                               risk_sensitive=int(np.any(np.ptp(scores[1],axis=-2)>0))))
    write(ROOT/'orders.csv',trials)
    write(ROOT/'cycles.csv',cycles)
    for random_start in (0,1):
        subset = [r for r in trials if r['random_start']==random_start]
        print(random_start,len(subset),'fixed',sum(r['outcome']=='fixed' for r in subset),
              'differ',sum(r['differs'] for r in subset),'risk active',sum(r['risk_events'] for r in subset),
              'risk sensitive',sum(r['risk_sensitive'] for r in subset))


if __name__=='__main__':
    run()

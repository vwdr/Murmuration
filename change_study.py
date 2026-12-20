"""Blind innovation trigger evaluated on paired hidden changes and controls."""
import csv
import numpy as np
from feedback import OUT, DT, NAMES, simulate
from feedback_study import summarize


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    def draws(seed,d,sd):
        return np.random.default_rng(seed).normal(size=(64,d))*sd
    release = draws(66000,3,.0001)
    before,after = draws(66002,2,.0003),draws(66003,2,.0003)
    epoch = 4*np.random.default_rng(66004).integers(181,720,64)
    rows = []
    for changed in (False,True):
        for detector in (False,True):
            alerts = [] if detector else None
            result = simulate(release,66001,bias=before,augment=True,alarms=alerts,
                              change=(epoch,after) if changed else None)
            m = summarize(*result)
            for i in (3,4):
                subset = []
                for j,stats in enumerate(result[-1][i-3]):
                    events = 4*np.flatnonzero(np.array(alerts)[:,i-3,j]) if detector else np.array([])
                    cut = epoch[j] if changed else 3601
                    delays = (events[events>=cut]-cut)*DT
                    subset.append(dict(changed=changed,detector=detector,trial=j,policy=NAMES[i],
                        change_s=cut*DT if changed else '',step_urad=np.linalg.norm(after[j]-before[j])*1e6 if changed else 0.,
                        early_alerts=sum(events<cut),alerts=len(events),delay_s=delays[0] if len(delays) else '',
                        coverage=stats[-1],nees=stats[1],**{k:v[i,j] for k,v in m.items()}))
                rows.extend(subset)
                dt = [r['delay_s'] for r in subset if r['delay_s']!='']
                print(changed,detector,NAMES[i],'coverage',result[-1][i-3,:,-1].mean(),
                      'early',sum(s['early_alerts'] for s in subset),'detected',len(dt),
                      'median latency',np.median(dt) if dt else None,'median RMS',np.median(m['rms_m'][i]))
    with (OUT/'change.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run()

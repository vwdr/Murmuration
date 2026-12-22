"""Replay fixed short-band guidance from two release geometries."""
from pathlib import Path
import numpy as np
import dynamics as D
from adaptive_study import audit, write
from compact_study import deployment, SHORT_M
from fisher_flight import survey
from imaging_audit import exposures
from mixed_roles import flight, SURVEY_ARCSEC, SURVEY_WIDTH
from network import scenarios

ROOT = Path('evidence/inverse')
CACHE = Path('runs/inverse')
STARTS = np.arange(114000,114024)
LAYOUTS = ('original','compact')


def track(seed,layout):
    with np.load(CACHE/f'{seed}-{layout}.npz') as flight_log:
        return tuple(flight_log[k] for k in ('path','commands','gains'))


def run(starts=STARTS,root=ROOT):
    CACHE.mkdir(parents=True,exist_ok=True)
    root.mkdir(parents=True,exist_ok=True)
    rows = []
    for layout in LAYOUTS:
        initial = deployment(starts) if layout=='compact' else None
        prefix = survey(starts,SURVEY_ARCSEC,False,SURVEY_WIDTH,initial_orbit=initial)
        batch = (*prefix[:5],*scenarios(starts))
        paths,commands,gains,stats = flight(batch,starts,np.zeros((len(starts),D.N),bool))
        gap_m = np.minimum(audit(prefix[0],prefix[1]),stats['gap_m'])
        for i,seed in enumerate(starts):
            np.savez(CACHE/f'{seed}-{layout}.npz',path=paths[i],commands=commands[i],gains=gains[i])
            samples = exposures(*track(seed,layout),seed)[0]
            radius_m = np.linalg.norm(samples[1],axis=1)
            rows.append(dict(seed=seed,layout=layout,gap_m=gap_m[i],safe=int(gap_m[i]>=D.KEEP),
                             min_mass_kg=paths[i,...,6].min(),samples=len(radius_m),
                             shortest_m=radius_m.min(),longest_m=radius_m.max(),
                             short_fraction=np.mean(radius_m<SHORT_M)))
        print(layout,'minimum gap m',gap_m.min(),'violations',sum(gap_m<D.KEEP))
    write(root/'flights.csv',rows)
    assert all(r['min_mass_kg']>=D.DRY for r in rows)


if __name__=='__main__':
    run()

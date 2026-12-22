"""Aggregate dependent skies, policies and noise draws before paired release resampling."""
import csv
import hashlib
import numpy as np
from imaging_audit import ROOT,HELD,TARGETS,frozen,write,REPLAY_TOL
from imaging_held import POLICIES
from imaging_validation import SELECTED
from aperture_audit import paired


def read(name):
    with (ROOT/f'{name}.csv').open() as stream:
        return list(csv.DictReader(stream))


def column(name,key,**filters):
    rows = [r for r in read(name) if all(r[k]==str(v) for k,v in filters.items())]
    by_case = {(int(r['start']),r['policy'],int(r['target'])):float(r[key]) for r in rows}
    shape = len(HELD),len(POLICIES),len(TARGETS)
    if len(rows)!=np.prod(shape) or len(by_case)!=len(rows):
        raise ValueError(f'Incomplete or duplicate comparisons in {name}')
    return np.array([[[by_case[s,p,t] for t in range(len(TARGETS))] for p in POLICIES] for s in HELD])


def report():
    for r in read(f'paths-{HELD[0]}'):
        arrays = frozen(int(r['start']),r['policy'])
        digest = hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()
        if digest!=r['sha256']:
            raise ArithmeticError('Frozen trajectory mismatch')
    def flown(key):
        return column('held',key,layout='flown')

    def inverse(key,penalty=SELECTED,integrated=0):
        return column('inverse',key,integrated=integrated,penalty=penalty)

    full,clean,phase,thermal = [flown(k) for k in ('full','clean','phase','thermal')]
    np.testing.assert_allclose(full,inverse('full','legacy'),atol=REPLAY_TOL,rtol=0)
    changes = {'Pointing only':clean-flown('ideal'),'Phase alone':phase-clean,
               'Thermal alone':thermal-clean,'Phase given thermal':full-thermal,
               'Thermal given phase':full-phase,'Interaction':full-phase-thermal+clean,
               'Uniform angle':column('held','full',layout='angle')-full,
               'Uniform radius':column('held','full',layout='radius')-full,
               'Both':column('held','full',layout='both')-full,
               'Radius matched RMS':column('controls','radius_matched')-full,
               'Bounded radius':column('controls','bounded_full')-full,
               'Bounded matched RMS':column('controls','bounded_matched')-full,
               'Ridge noisy':inverse('full')-full,'Ridge clean':inverse('clean')-clean,
               'Motion and gain':inverse('full','legacy',1)-full,
               'Absolute flux (Jy)':inverse('abs_flux_jy')-inverse('abs_flux_jy','legacy'),
               'Probe RMS (mJy)':inverse('probe_mjy')-inverse('probe_mjy','legacy')}
    contrasts = [paired(label,delta.mean((1,2))) for label,delta in changes.items()]
    write(ROOT/'paired.csv',contrasts)
    for r in contrasts:
        print('{contrast} {mean:.5f} [{lo:.5f}, {hi:.5f}]'.format(**r))
    for i,policy in enumerate(POLICIES):
        print(policy,'legacy and selected by target',full[:,i].mean(0),inverse('full')[:,i].mean(0))


if __name__=='__main__':
    report()

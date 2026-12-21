"""Fit local role credit on repeated phase and thermal draws, resampling whole releases."""
from pathlib import Path
import numpy as np
from mixed_roles import (TRAIN, ROOT as ORIGINAL, D, SURVEY_ARCSEC, SURVEY_WIDTH, TARGETS,
                         prepare, initial_cues, flight, measure, fit)

ROOT = Path('evidence/risk')
CACHE = Path('runs/risk')
TRAIN_DRAWS = 6
REPLICATES = 512
BOOT_SEED = 1632
REPLAY_TOL = 1e-9
PENALTY = 1.


def predict(cues,coefficients):
    """Predicted reduction in normalized image error for each vehicle and target."""
    center,scale,bias,slopes = coefficients
    return (cues-center)/scale@slopes+bias


def forecast(cues):
    """Estimate sensitivity to training release selection, keeping each fleet together."""
    with np.load(ROOT/'training.npz') as archive:
        training = archive['cues']
        gain = archive['gain'].mean(-1)
    nominal = predict(cues,fit(training,gain))
    rng = np.random.default_rng(BOOT_SEED)
    indices = rng.integers(len(training),size=(REPLICATES,len(training)))
    estimates = np.stack([predict(cues,fit(training[j],gain[j])) for j in indices])
    return nominal,estimates.std(0,ddof=1)


def train():
    ROOT.mkdir(exist_ok=True,parents=True)
    batch = prepare(TRAIN,SURVEY_ARCSEC,False,SURVEY_WIDTH)
    cues = initial_cues(batch)
    errors = np.empty((D.N+1,len(TRAIN),len(TARGETS),TRAIN_DRAWS))
    for case in range(D.N+1):
        roles = np.broadcast_to(np.arange(D.N)==case-1,cues.shape[:2])
        paths,commands,gains,_ = flight(batch,TRAIN,roles)
        for j,seed in enumerate(TRAIN):
            for target in range(len(TARGETS)):
                args = paths[j],commands[j],gains[j],seed,target,1
                errors[case,j,target] = [measure(*args,first_draw=k)[0] for k in range(TRAIN_DRAWS)]
        print('Long vehicle',case-1,'mean error',errors[case].mean((0,2)))
    with np.load(ORIGINAL/'credit.npz') as original:
        np.testing.assert_array_equal(TRAIN,original['starts'])
        np.testing.assert_allclose(cues,original['cues'],atol=REPLAY_TOL,rtol=0)
        np.testing.assert_allclose(errors[...,0],original['errors'],atol=REPLAY_TOL,rtol=0)
    gain = errors[0,:,None]-errors[1:].transpose(1,0,2,3)
    np.savez(ROOT/'training.npz',cues=cues,gain=gain,starts=TRAIN)
    print('Fraction with both gain signs',((gain.min(-1)<0)&(gain.max(-1)>0)).mean((0,1)))


if __name__=='__main__':
    train()

"""Copy no flight decisions after the burn epoch into the counterfactual experiment."""
from pathlib import Path
import numpy as np
from inverse_flights import run

ROOT = Path('evidence/utility')
CACHE = Path('runs/utility')
PILOT = np.arange(116000,116004)
HELD = np.arange(116100,116124)


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    run(np.r_[PILOT,HELD],ROOT)

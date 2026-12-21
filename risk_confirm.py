"""New releases for the one sky where the cautious policy still chose long roles."""
import numpy as np
from risk_study import ROOT,run

CONFIRM = np.arange(104000,104192)
SMALL_SOURCE = 1


if __name__=='__main__':
    run(CONFIRM,[SMALL_SOURCE],ROOT/'confirmation')

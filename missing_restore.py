"""Export component lists and pipeline restoration for an independent implementation."""
import numpy as np
from reliability import conditions, STARTS
from inverse_flights import LAYOUTS
from scale_clean import geometry, deconvolve
from missing_entropy import CACHE


if __name__=='__main__':
    for layout in LAYOUTS:
        for target,drift,uv,vis,phot,_,_ in conditions(STARTS[0],layout):
            if drift:
                model = deconvolve(geometry(uv),vis,phot)[0]
                np.savez(CACHE/f'check-{layout}-{target}.npz',model=model,uv=uv,vis=vis)

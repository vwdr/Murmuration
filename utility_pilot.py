"""Choose penalty scales from local pilot contrasts without using image scores."""
import numpy as np
from inverse_flights import LAYOUTS
from utility_releases import PILOT
from utility_local import packets, tables
from reliability import conditions


if __name__=='__main__':
    deltas = []
    for seed in PILOT:
        for layout in LAYOUTS:
            packet = packets(seed,layout)
            matrix,seen,edges,dv = packet
            print(seed,layout,seen.sum(1),len(edges))
            for _,drift,_,vis,phot,_,_ in conditions(seed,layout):
                if drift:
                    scores,_ = tables(packet,vis[:len(matrix)],phot)
                    coast = scores[...,0].sum(axis=2)
                    deltas.append(coast[:,:,1:]-coast[:,:,:1])
    for component in np.stack(deltas,axis=1):
        print(np.quantile(abs(component),[.25,.5,.75,.9,1]))

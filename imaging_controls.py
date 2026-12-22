"""Control for radial support and correlated power without changing a single command."""
import numpy as np
import instrument as I
from planning_images import reconstruct
from imaging_audit import (ROOT,HELD,TARGETS,DRAWS,frozen,exposures,coverage,source,score,write)
from imaging_held import POLICIES


def interior(samples,radial):
    """Uniform radial bins inside the observed projected annulus, with original angles."""
    minimum,maximum = np.percentile(np.linalg.norm(samples[1],axis=-1),[0,100])
    length = np.linalg.norm(radial[1],axis=-1,keepdims=True)
    updated = minimum+(maximum-minimum)*length/maximum
    return (radial-radial[1])+radial[1]*updated/length


def run():
    rows = []
    for policy in POLICIES:
        for seed in HELD:
            samples,gain,phase,noise = exposures(*frozen(seed,policy),seed)
            radial = coverage(samples,'radius',seed)
            bounded = interior(samples,radial)
            for target in range(len(TARGETS)):
                native = gain*source(samples,target)
                row = dict(start=seed,policy=policy,target=target)
                for name,locations in [('radius',radial),('bounded',bounded)]:
                    signal = gain*source(locations,target)
                    ratio = np.linalg.norm(native)/np.linalg.norm(signal)
                    row[name+'_scale'] = ratio
                    for suffix,scale in [('_matched',ratio),('_full',1.)]:
                        if name=='radius' and suffix=='_full':
                            continue
                        vis = signal*scale*phase[:DRAWS]+noise[:DRAWS]
                        row[name+suffix] = np.mean([score(reconstruct(locations[1]/I.WAVE,v),target)
                                                   for v in vis])
                rows.append(row)
        print(policy,'done')
    write(ROOT/'controls.csv',rows)
    for key in ('radius_matched','bounded_full','bounded_matched'):
        print(key,np.mean([r[key] for r in rows]))


if __name__=='__main__':
    run()

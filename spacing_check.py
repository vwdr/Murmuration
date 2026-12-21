"""Post hoc imaging diagnostic with fixed exposure count and synthetic baselines."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from planning_images import (I, D, restored, reconstruct, draw, STARTS, WIDTH_SCALE,
                             CUT, FLUX_JY, HALF_CROP_PIX, coords, predict, observing,
                             ROOT, CACHE, RADII_ARCSEC, sky_frame, write)
from planning_study import POLICIES

COMPRESSION = .35
CASES = ('actual','ideal','compressed','ideal_short')
TITLES = ('Sky truth','Observed','Noise free','Short + long','Short + long, ideal')
IMAGE_LIMIT = .075


def diagnose():
    rows, examples = [], []
    for radius in RADII_ARCSEC:
        truth = restored(I.lens(radius*I.ARC,WIDTH_SCALE))
        with np.load(CACHE/f'{radius}.npz') as archive:
            orbit,commands,gains = (archive[key] for key in ('orbit','commands','gains'))
        for angle in (0,90):
            offset = int(angle==90)*2*len(POLICIES)*len(STARTS)
            for i,seed in enumerate(STARTS):
                j = offset+i
                positions = sky_frame(orbit[j,CUT:],bool(angle))
                baseline_m = D.baselines(positions)
                mask = observing(commands[j:j+1])[0,CUT:]
                phase,noise = draw(i,STARTS.start)
                scores = dict(radius_arcsec=radius,angle_deg=angle,start=seed)
                images = [truth]
                for compress in (False,True):
                    # Replace alternate pairs, keeping the number of exposures fixed.
                    projected = baseline_m.copy()
                    if compress:
                        projected[:,::2] *= COMPRESSION
                    mid = (projected[1:]+projected[:-1])/2
                    uv = mid[mask,:2]/I.WAVE
                    edge = predict(radius,coords(projected),WIDTH_SCALE)
                    center = predict(radius,coords(mid),WIDTH_SCALE)
                    vis = FLUX_JY*(edge[1:]+4*center+edge[:-1])/6
                    noisy = vis*gains[j]*phase[0]+noise[0]
                    for ideal,samples in enumerate((noisy,vis)):
                        image = restored(reconstruct(uv,samples[mask]))
                        scores[CASES[2*int(compress)+ideal]] = np.linalg.norm(image-truth)
                        images.append(image)
                if seed==STARTS.start and angle==0:
                    examples.append(images)
                rows.append(scores)
    write(ROOT/'spacing.csv',rows)
    for name in CASES:
        print(name,np.mean([row[name] for row in rows]))
    fig,axes = plt.subplots(2,5,figsize=(12,5.25),layout='constrained',sharex=True,sharey=True)
    limit = (HALF_CROP_PIX+.5)*I.DX/I.ARC
    for j,sky in enumerate(examples):
        axes[j,0].set_ylabel('Offset (arcsec)')
        for column,(axis,image) in enumerate(zip(axes[j],sky,strict=True)):
            layer = axis.imshow(image,cmap='gray',origin='lower',extent=(-limit,limit,-limit,limit),
                                vmin=0,vmax=IMAGE_LIMIT)
            if j==0:
                axis.set_title(TITLES[column],fontsize=11)
            if j==1:
                axis.set_xlabel('Offset (arcsec)')
            axis.set_xticks([-1,0,1])
            axis.set_yticks([-1,0,1])
    fig.colorbar(layer,ax=axes,label='L2-normalized intensity (dimensionless)',shrink=.75)
    fig.savefig(ROOT/'Spacing.png',dpi=160)


if __name__=='__main__':
    diagnose()

"""Use one fixed flight above and release-paired comparisons below."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import instrument as I
from imaging_audit import ROOT,CACHE,HELD,sky,exposures,frozen,source,coverage
from imaging_report import read
from imaging_movie import stronger
from planning_images import restored,reconstruct

DPI = 170
TARGET = 0
DARK = '#1f303f'
TEAL = '#096d6c'
CLAY = '#a14c2b'


def render():
    seed = HELD[0]
    samples,gain,phase,noise = exposures(*frozen(seed,'short'),seed)
    radial = coverage(samples,'radius',seed)
    signal = gain*source(samples,TARGET)
    full = signal*phase[0]+noise[0]
    uv = samples[1]/I.WAVE
    truth = sky(TARGET)[0]
    maps = [truth,restored(reconstruct(uv,signal)),restored(reconstruct(uv,full)),
            restored(stronger(uv,full)),restored(reconstruct(radial[1]/I.WAVE,
            gain*source(radial,TARGET)*phase[0]+noise[0]))]
    titles = ('Reference sky','Noiseless','Flight noise','Stronger ridge','Uniform radii¹')
    fig = plt.figure(figsize=(12,6.4),layout='constrained')
    outer = fig.add_gridspec(2,1,height_ratios=(1,1.22))
    top = outer[0].subgridspec(1,5)
    lower = outer[1].subgridspec(1,2)
    span = len(truth)*I.DX/I.ARC/2
    for i,(image,title) in enumerate(zip(maps,titles,strict=True)):
        ax = fig.add_subplot(top[i])
        ax.imshow(image,origin='lower',extent=(-span,span,-span,span),cmap='gray',
                  vmin=0,vmax=max(m.max() for m in maps))
        ax.set_title(title,fontsize=11,color=DARK)
        ax.set_xticks([])
        ax.set_yticks([])
        if i==0:
            ax.plot([-.99,-.49],[-1.,-1.],color='white',lw=2)
            ax.text(-.99,-.88,'0.5 arcsec',color='white',size=9)
        else:
            ax.text(-1.11,-1.1,f'L2 = {np.linalg.norm(image-truth):.3f}',color='white',size=9)
    contrasts = {r['contrast']:r for r in read('paired')}
    for col,(heading,names) in enumerate([
        ('Instrument and solver', [('Phase alone','Phase alone'),('Thermal alone','Thermal alone'),
         ('Phase given thermal','Phase added to thermal'),('Ridge noisy','Stronger ridge, noisy'),
         ('Ridge clean','Stronger ridge, clean')]),
        ('Synthetic coverage¹',[('Uniform angle','Angle only'),('Uniform radius','Radius only'),
         ('Both','Angle and radius'),('Radius matched RMS','Radius, matched RMS'),
         ('Bounded matched RMS','Within annulus, matched RMS')])]):
        ax = fig.add_subplot(lower[col])
        for j,(key,_) in enumerate(names):
            lo,mean,hi = [float(contrasts[key][k]) for k in ('lo','mean','hi')]
            ax.errorbar(mean,j,xerr=[[mean-lo],[hi-mean]],fmt='o',color=TEAL if mean<0 else CLAY,capsize=3)
        ax.axvline(0,color='.5',lw=.8)
        ax.set_yticks(range(len(names)),[label for _,label in names],fontsize=9)
        ax.set_ylim(len(names)-.5,-.5)
        ax.tick_params(axis='y',length=0)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_xlabel('Change in normalized L2 error (unitless)',fontsize=9)
        ax.set_title(heading,fontsize=11,color=DARK)
    fig.supxlabel('¹ Synthetic sampling only.   Top   /   Release 113000, short roles, draw 0.     Bottom   /   24 paired releases, mean and 95% bootstrap interval.',fontsize=9,color=DARK)
    fig.savefig(CACHE/'Murmuration-Imaging.png',dpi=DPI)
    fig.savefig(ROOT/'Comparison.png',dpi=120)


if __name__=='__main__':
    render()

"""Trace the S1 fit and a paired adverse case. Run after dispersion.py."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from stari import OUT, start, trim, coast, path

def plot():
    a = np.loadtxt(OUT/'S1.csv',delimiter=',',skiprows=1)
    errors = np.loadtxt(OUT/'dispersion.csv',delimiter=',',skiprows=1)
    worst = errors[np.argmax(errors[:,-1]-errors[:,-2])]
    y = start([100.])
    both = np.concatenate([y,trim(y)[0]])
    both[:,1,3:6] += worst[2:5]*.001
    miss = path(coast(both))
    fig,axes = plt.subplots(2,1,figsize=(10,5.7),sharex=True,layout='constrained')
    for ax,title,values in zip(axes,['S1    /    nominal release',
                 f'S1    /    largest regression     ·     σ = {worst[0]:g} mm/s     ·     trial {int(worst[1])}'],
                 [a[:,2:],miss]):
        ax.axvspan(0,1,color='#edeff1',lw=0)
        ax.axhline(0,color='#adb2b7',lw=.7)
        for j,(label,c) in enumerate([('Uncorrected','#78736d'),('Trimmed','#104e8c')]):
            ax.plot(a[:,0]/a[-1,0]*5,values[:,j],lw=1.65,c=c,label=label)
        ax.set_title(title,loc='left',size=11,pad=10)
        ax.set_ylabel('Path offset (m)')
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_xlim(0,5)
    axes[0].legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1),frameon=False,fontsize=9)
    axes[0].text(.5,.93,'Fit',ha='center',va='top',transform=axes[0].get_xaxis_transform(),fontsize=9)
    axes[1].set_xlabel('Orbital periods since release')
    fig.savefig(OUT/'Alignment.png',dpi=170)

if __name__=='__main__':
    plot()

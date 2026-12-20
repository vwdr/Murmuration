"""Audit paired records and visualize the failure of a fixed source model."""
import numpy as np
from analysis import read,OUT,plt,NAMES


def compare():
    first,second = read('joint-first'),read('joint')
    assert len(first)==len(second)==4608
    for key in ('model','seed','path_um','radius_as','width'):
        np.testing.assert_array_equal(first[key],second[key])
    np.testing.assert_allclose(first['fixed_mas'],second['fixed_mas'],atol=1e-6)
    print('All rows kept. Flags before and after',first['flag'].sum(),second['flag'].sum())
    widths = [1,1.075,1.1]
    for prefix in NAMES:
        g = second[np.char.startswith(second['model'],prefix)]
        for width in widths:
            sub = g[g['width']==width]
            print(prefix,width,'fixed, profiled',*[abs(sub[key]).mean() for key in ['fixed_mas','joint_mas']])
    warm = second[np.char.startswith(second['model'],'survey')]
    fig,axes = plt.subplots(1,2,figsize=(12,5.5),facecolor='#08131f')
    fig.subplots_adjust(left=.09,right=.97,top=.71,bottom=.22,wspace=.23)
    fig.text(.06,.88,'What if the background source is wider than expected?',color='white',fontsize=20,weight='bold')
    fig.text(.06,.80,'Imitation + RL   /   Mean absolute radius error in milliarcseconds   /   Smaller is better',color='#bdd0da',fontsize=12)
    for ax,um in zip(axes,[0,100]):
        ax.set_facecolor('#08131f')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors='#bdd0da',pad=6)
        ax.set_title('Ideal calibration' if um==0 else '100 µm station path error',loc='left',color='white',fontsize=13)
        ax.set_xticks(range(3),['Expected width','7.5% wider','10% wider'])
        ax.set_ylim(0,1.65)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#233548')
        for col,k,offset in [('#ff986e','fixed_mas',-.18),('#69dbcc','joint_mas',.18)]:
            heights = [abs(warm[(warm['path_um']==um)&(warm['width']==w)][k]).mean() for w in widths]
            bars = ax.bar(np.arange(3)+offset,heights,width=.32,color=col)
            ax.bar_label(bars,fmt='%.2f',color=col,padding=4)
    fig.text(.09,.075,'■   Fixed source width',color='#ff986e',fontsize=12)
    fig.text(.36,.075,'■   Width estimated from measurements',color='#69dbcc',fontsize=12)
    fig.text(.94,.075,'20 DEC 2026',ha='right',color='#bdd0da')
    fig.savefig(OUT/'width.png',dpi=120)


if __name__=='__main__':
    compare()

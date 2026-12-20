"""Render the measured encounter on start 40020. No interpolated screen paths."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from evaluate import simulate
import dynamics as D

BASE, INK, DIM = '#08131f','#eff6fa','#a1b5c9'
RED, BLUE = '#ff896d','#53e0cd'


def trace(model):
    h,u,_ = simulate(model,[40020])
    y = h[:,0]
    records = [y[0]]
    for a in u[0]:
        for _ in range(18):
            y = D.propagate(y,a[None],dt=5.)
            records.append(y[0])
    y = np.stack(records)
    xyz = y[:,:,:3]-y[:,:,:3].mean(1,keepdims=True)
    gap = D.norm(D.baselines(y))[...,0].min(-1)
    return xyz,gap


def render(path):
    flights = [trace('scratch33'),trace('survey33')]
    t = np.arange(len(flights[0][1]))/12
    fig = plt.figure(figsize=(14.4,8.1),facecolor=BASE)
    def title(x,y,s,size=12,c=INK,weight='normal',align='left'):
        return fig.text(x,y,s,fontsize=size,color=c,fontweight=weight,ha=align)
    title(.048,.941,'MURMURATION     /     FLIGHT LOG     02                                     20 DEC 2026',11,DIM)
    title(.048,.865,'What happens when two telescopes get too close?',25,weight='bold')
    timer = title(.95,.87,'',18,BLUE,align='right')
    title(.048,.815,'Start 40020    •    Training seed 33    •    Same survey reward and initial conditions    •    3D positions relative to the fleet center',12,DIM)
    ax = fig.add_axes([.703,.325,.25,.383],facecolor=BASE)
    ax.set(xlim=(0,120),ylim=(0,385),xticks=[0,30,60,90,120],yticks=[0,100,200,300])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=DIM,labelsize=10,length=0,pad=7)
    ax.grid(color='#203549',lw=.8)
    ax.axhspan(0,100,color=RED,alpha=.13)
    ax.axhline(100,color=RED,lw=1,ls='--')
    ax.set_xlabel('Elapsed minutes',color=DIM,labelpad=8)
    ax.text(116,14,'100 m exclusion zone',color=RED,ha='right',size=10)
    title(.70,.747,'Closest pair  /  meters',14)
    artists = []
    for i,(color,method) in enumerate([(RED,'RL from scratch'),(BLUE,'Imitation + RL')]):
        offset = .045+i*.32
        title(offset,.747,method,15,color,'bold')
        a = fig.add_axes([offset-.045,.213,.385,.555],projection='3d',facecolor='none')
        a.set(xlim=(-1050,1050),ylim=(-1050,1050),zlim=(-550,550))
        a.set_box_aspect((2.1,2.1,1.1),zoom=1.03)
        a.set_proj_type('ortho')
        a.view_init(28,-62)
        a.set_axis_off()
        for k in range(-1000,1001,500):
            for x,y in [([k,k],[-1000,1000]),([-1000,1000],[k,k])]:
                a.plot(x,y,[-550,-550],color='#284053',lw=.7)
        a.text(-1000,-1150,-550,'500 m grid',color=DIM,fontsize=9)
        trails = [a.plot([],[],[],lw=1.6,color=color,alpha=.68)[0] for j in range(D.N)]
        pts = a.plot([],[],[],ls='',marker='o',ms=6,color=color,mec='white',mew=.6)[0]
        hit = a.plot([],[],[],color='#ffdf84',lw=2,marker='o',ms=10,mfc='none')[0]
        graph = ax.plot([],[],lw=2.2,color=color)[0]
        label = title(offset,.22,'',13,color)
        artists.append((trails,pts,hit,graph,label))
    msg = title(.048,.117,'',17,weight='bold')
    note = title(.048,.064,'',12,DIM)
    def draw(k):
        timer.set_text(f'T + {int(t[k]):03d}m {k%12*5:02d}s')
        for (xyz,gap),(trails,pts,hit,graph,label) in zip(flights,artists):
            for j,tr in enumerate(trails):
                tr.set_data_3d(*xyz[:k+1,j].T)
            pts.set_data_3d(*xyz[k].T)
            pair = D.norm(xyz[k,D.I]-xyz[k,D.J]).argmin()
            hit.set_data_3d(*(xyz[k,[D.I[pair],D.J[pair]]].T if gap[k]<100 else np.empty((3,0))))
            graph.set_data(t[:k+1],gap[:k+1])
            label.set_text(f'Now  {gap[k]:.1f} m      Minimum  {gap[:k+1].min():.1f} m')
        if k==0:
            msg.set_text('Two controllers start from exactly the same formation.')
            note.set_text('Both command eight spacecraft. Only the second controller learned from a flocking expert before reinforcement learning.')
        elif flights[0][1][k]<100:
            msg.set_text('Spacecraft 6 and 7 cross the 100 m limit in the cold-start run.')
            note.set_text('Yellow marks the pair. The graph measures three-dimensional separation, even when the projected paths overlap.')
        elif min(flights[0][1][:k+1])<100:
            msg.set_text('The pair separates again. The run still counts as a violation.')
            note.set_text('This is one selected failure. Across 96 matched evaluations, cold-start RL breached the limit 3 times and the warm start 0 times.')
        else:
            msg.set_text('Watch the orange trajectories approach each other.')
            note.set_text('Both runs use the same thrust limit. A close approach is a violation of the design rule, even without physical contact.')
    k0 = flights[0][1].argmin()
    print('Closest approach at second',k0*5,'sampled minima',[g.min() for _,g in flights])
    draw(k0)
    fig.savefig(path+'.png',dpi=100)
    writer = FFMpegWriter(fps=12,codec='libx264',extra_args=['-crf','20','-pix_fmt','yuv420p','-movflags','+faststart'])
    with writer.saving(fig,path+'.mp4',dpi=100):
        for k in [0]*25+list(range(0,len(t),6))+[len(t)-1]*35:
            draw(k)
            writer.grab_frame()
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output',default='runs/encounter')
    render(p.parse_args().output)

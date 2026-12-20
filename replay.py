"""Native flight replay, with optional offline render and time scrubbing."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
from evaluate import simulate
import dynamics as D
import instrument as inst


def replay(models, seed, output):
    if output:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Slider, Button
    theme = '#091522'
    plt.rcParams.update({'figure.facecolor':theme,'axes.facecolor':'#101f30',
        'axes.edgecolor':'#324456','text.color':'#f1f5fb','axes.labelcolor':'#9aadc0',
        'xtick.color':'#9aadc0','ytick.color':'#9aadc0','font.size':9})
    flights = []
    for model in models:
        h = simulate(model,[seed])[0][0]
        sky,uv,vis = inst.observe(h,seed)
        rel = h[:,:,:3]-h[:,:,:3].mean(1,keepdims=True)
        gaps = D.closest(h[:-1],h[1:])
        flights.append((h,rel,uv,vis,gaps))
    fig = plt.figure(figsize=(13,7.5),dpi=100)
    fig.text(.048,.926,'Murmuration',fontsize=23,fontweight='bold')
    fig.text(.049,.882,f'8 spacecraft   /   1.3 mm   /   Einstein radius {inst.THETA/inst.ARC:.3f}″   /   Start {seed}',color='#acbfd3',fontsize=11)
    clock = fig.text(.95,.921,'',ha='right',fontsize=17)
    axes = fig.subplots(2,4,gridspec_kw={'width_ratios':[1.18,1,1,1]})
    fig.subplots_adjust(left=.048,right=.955,top=.79,bottom=.15,hspace=.38,wspace=.26)
    for ax, title in zip(axes[0],['Formation • km','Fourier plane • Mλ','Dirty map • Jy/beam','Pair clearance • m']):
        ax.set_title(title,pad=13,loc='left',fontsize=11)
    extent = max(np.abs(f[1][:,:,:2]).max() for f in flights)*.00112
    bound = max(np.abs(f[2]).max() for f in flights)*1.07e-6
    top = max(f[-1].max() for f in flights)*1.1
    artists = []
    for row, (model,(h,rel,uv,v,gaps)) in enumerate(zip(models,flights)):
        a,b,c,d = axes[row]
        color = ['#77e9db','#ffbd85'][row]
        a.set(xlim=(-extent,extent),ylim=(-extent,extent),aspect='equal')
        a.grid(alpha=.12)
        a.text(.05,.91,model,transform=a.transAxes,color=color,weight='bold',fontsize=11)
        trails = [a.plot([],[],lw=1,color=color,alpha=.62)[0] for _ in range(D.N)]
        dots = a.scatter([],[],s=24,c=color,edgecolor='white',linewidth=.4,zorder=3)
        pair = a.plot([],[],lw=1.5,color='#ff6c72')[0]
        b.set(xlim=(-bound,bound),ylim=(-bound,bound),aspect='equal')
        b.axhline(0,color='#344455',lw=.7)
        b.axvline(0,color='#344455',lw=.7)
        points = b.scatter([],[],s=1,alpha=.6,color=color)
        img = c.imshow(sky,origin='lower',extent=(-4,4,-4,4),cmap='magma',vmin=-.05,vmax=.12)
        c.set_xlabel('Sky offset (arcsec)')
        d.set(xlim=(0,120),ylim=(0,top),xlabel='Elapsed minutes')
        d.axhspan(0,D.KEEP,color='#ff6c72',alpha=.17)
        d.axhline(D.KEEP,color='#ff6c72',linestyle='--',lw=1)
        trace = d.plot([],[],color=color,lw=1.8)[0]
        stat = d.text(.05,.9,'',transform=d.transAxes)
        artists.append((trails,dots,pair,points,img,trace,stat))
    def draw(t):
        t = int(t)
        clock.set_text(f'T + {t*D.DT/60:05.1f} min')
        for (h,rel,uv,v,gaps),(trails,dots,pair,points,img,trace,stat) in zip(flights,artists):
            for i,tr in enumerate(trails):
                tr.set_data(rel[:t+1,i,:2].T/1000)
            dots.set_offsets(rel[t,:,:2]/1000)
            k = D.norm(D.baselines(h[t])).argmin()
            pair.set_data(rel[t,[D.I[k],D.J[k]],:2].T/1000 if gaps[t-1]<D.KEEP else np.empty((2,0)))
            plane = uv[:t].reshape(-1,2)/1e6
            points.set_offsets(np.vstack([plane,-plane]))
            img.set_data(inst.dirty(uv[:t],v[:t]))
            trace.set_data(np.arange(1,t+1)*D.DT/60,gaps[:t])
            stat.set_text(f'Min {gaps[:t].min():.1f} m')
            stat.set_color('#ff7777' if gaps[:t].min()<D.KEEP else '#e8f3ff')
    draw(D.STEPS)
    if output:
        fig.text(.05,.047,'Centered inertial XY projection   /   Signed dirty maps on a fixed scale   /   Red zone below 100 m',color='#acbfd3')
        if output.endswith('.gif'):
            ani = FuncAnimation(fig,draw,frames=range(2,D.STEPS+1,2),interval=180)
            ani.save(output,writer='pillow',fps=6,dpi=80)
        else:
            fig.savefig(output)
    else:
        slider = Slider(fig.add_axes([.18,.045,.72,.028]),'Step',1,D.STEPS,valinit=D.STEPS,valstep=1)
        slider.on_changed(draw)
        play = Button(fig.add_axes([.035,.03,.074,.05]),'Play',color='#24506a',hovercolor='#286580')
        timer = fig.canvas.new_timer(interval=180)
        def tick():
            slider.set_val(slider.val%D.STEPS+1)
        def toggle(_):
            if play.label.get_text()=='Play':
                timer.start()
                play.label.set_text('Pause')
            else:
                timer.stop()
                play.label.set_text('Play')
            fig.canvas.draw_idle()
        timer.add_callback(tick)
        play.on_clicked(toggle)
        plt.show()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',nargs=2,default=['expert','drift'])
    parser.add_argument('--seed',type=int,default=20004)
    parser.add_argument('--out')
    args = parser.parse_args()
    replay(args.models,args.seed,args.out)

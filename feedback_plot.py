"""Diagnostic film for the archived failure plus detector performance figure."""
import csv
import subprocess
import numpy as np
from PIL import Image,ImageDraw
from feedback import OUT, simulate, DT
from scenery import text,WHITE,GRAY
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def failures():
    with (OUT/'change.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['changed']=='True' and r['policy']=='trigger']
    fig,ax = plt.subplots(figsize=(10,4.4),layout='constrained')
    for detect,color,name in [('False','#9b9994','Fixed bias model'),('True','#195789','With change detection')]:
        a = [r for r in rows if r['detector']==detect]
        x,y = np.array([[float(r['step_urad']),100*float(r['coverage'])] for r in a]).T
        ax.scatter(x,y,color=color,label=name,s=21)
        if detect=='True':
            miss = [r['delay_s']=='' for r in a]
            ax.scatter(x[miss],y[miss],facecolors='none',edgecolors='#b34420',s=100,label='Missed changes')
            print('Missed trials',[(r['trial'],round(float(r['step_urad']),1)) for r in a if not r['delay_s']])
    ax.axhline(95,ls='--',lw=.9,color='#333333')
    ax.set(xlabel='Bearing bias change (µrad)',ylabel='State components inside 95% intervals (%)',ylim=(0,103))
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower right',frameon=False)
    fig.savefig(OUT/'Misses.png',dpi=155)


def film():
    err = np.random.default_rng(63000).normal(size=(128,3))[126:127]*.0001
    a,_,dv,_,_ = simulate(err,63001)
    a,dv = a[:,:,0],dv[:,:,0]*1000
    x = 158+np.arange(len(a))*1368/3600
    bg = Image.new('RGB',(1600,900),'#060c16')
    d = ImageDraw.Draw(bg)
    colors = {1:'#e7b06a',3:'#8dc7ff',4:'#f0f3f7'}
    for i,l,label in [(1,158,'Initial trim'),(3,555,'Periodic feedback'),(4,1030,'Triggered feedback')]:
        d.line((l,58,l+36,58),fill=colors[i],width=4)
        text(d,l+50,58,label,23)
    for y,lim in [(263,5),(633,.4)]:
        for val in (lim,0,-lim):
            at = y-130*val/lim
            d.line((158,at,1526,at),fill='#42556a',width=1)
            text(d,136,at,f'{val:g} m',19,GRAY,'mono','rm')
    for k in range(6):
        at = x[k*720]
        for y in (263,633):
            d.line((at,y-130,at,y+130),fill='#233242')
        text(d,at,802,str(k),19,GRAY,'mono','mm')
    text(d,842,851,'Orbital periods',21,WHITE,'regular','mm')
    text(d,1280,104,'Projected path',19,GRAY)
    text(d,158,476,'Impulse times',19,GRAY)
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900',
           '-r','24','-i','-','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',
           str(OUT/'Feedback.mp4')]
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for frame in range(24*22):
        j = min(3600,round(frame*3600/480))
        im = bg.copy()
        d = ImageDraw.Draw(im)
        for i in (1,3,4):
            text(d,[0,208,0,605,1080][i],90,f'{dv[:j+1,i].sum():.3f} mm/s',17,colors[i],'mono')
            for y,lim in ([(263,5)] if i==1 else [(263,5),(633,.4)]):
                v = y-a[:j+1,i]*130/lim
                d.line(list(zip(x[:j+1],v)),fill=colors[i],width=3 if i==3 else 2)
                d.ellipse((x[j]-4,v[-1]-4,x[j]+4,v[-1]+4),fill=colors[i])
            if i>1:
                for at in x[:j+1][dv[:j+1,i]>0]:
                    z = 433 if i==3 else 451
                    d.line((at,z-12,at,z),fill=colors[i],width=3)
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('Encoder failed')
    im.save(OUT/'Feedback.png')
    print('peak offsets',abs(a).max(0))


if __name__=='__main__':
    failures()
    film()

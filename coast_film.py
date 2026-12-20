"""Measured M04/M05 range after loss of thrust. Time compressed 180:1."""
import subprocess
from PIL import Image,ImageDraw
import numpy as np
from horizon import trajectories
from scenery import W,H,text

PAPER = '#f4f3ef'
BLACK = '#161615'
GRAY = '#575755'
RED = '#a02f21'


def plot(ranges,i):
    im = Image.new('RGB',(W,H),PAPER)
    d = ImageDraw.Draw(im)
    text(d,85,83,'Separation after loss of thrust',42,BLACK,'regular')
    text(d,86,145,'M04 and M05     /     All engines off at 01:40:30 mission time',21,GRAY,'mono')
    x = np.linspace(136,1084,721)
    def y(r): return 730-r*1.56
    for val in [0,50,100,150,200,250,300]:
        d.line((x[0],y(val),x[-1],y(val)),fill=RED if val==100 else '#d5d4cf')
        text(d,111,y(val),str(val),17,RED if val==100 else GRAY,'mono','rm')
    for j in range(0,61,10):
        text(d,x[j*12],757,str(j),17,GRAY,'mono','mm')
    text(d,85,215,'Distance (m)',19,BLACK)
    text(d,600,807,'Minutes since thrust loss',20,BLACK,'regular','mm')
    text(d,147,y(100)-17,'100 m limit',17,RED)
    for k in range(0,476,12):
        d.line((610,260+k,610,266+k),fill='#898883')
    text(d,610,229,'30 min',16,GRAY,'mono','mm')
    text(d,1163,220,'Lowest range so far',20,BLACK)
    for j,(name,r) in enumerate(zip(['Local policy','30 min predictor','60 min predictor'],ranges)):
        c = ['#94928c','#51504b',BLACK][j]
        points = list(zip(x[:i+1],y(r[:i+1])))
        if j==1:
            for k in range(0,i,10): d.line(points[k:k+7],fill=c,width=3)
        else:
            d.line(points,fill=c,width=3)
        a,b = points[-1]
        d.ellipse((a-5,b-5,a+5,b+5),fill=RED if r[i]<100 else c)
        yy = 300+145*j
        if j==1:
            for p in range(1163,1223,16): d.line((p,yy,p+8,yy),fill=c,width=3)
        else: d.line((1163,yy,1223,yy),fill=c,width=3)
        text(d,1240,yy,name,21,BLACK)
        closest = min(r[:i+1])
        text(d,1240,yy+46,f'{closest:.1f} m',30,RED if closest<100 else BLACK,'mono')
    text(d,1163,759,f'+{i*5//60:02}:{i*5%60:02}',26,BLACK,'mono')
    note = ('The three flights differ only in the guidance used before the outage.' if i<360 else
            'The 30-minute check ends while the spacecraft are still closing.' if ranges[1][:i+1].min()>=100 else
            'The 30-minute predictor missed a later breach. The one-hour predictor cleared the limit in this case.')
    text(d,86,862,note,21,BLACK)
    return im


if __name__=='__main__':
    series = []
    for policy in ['survey22','guard-survey22','long-survey22']:
        h = trajectories(policy)
        series.append(np.linalg.norm(h[:,4,:3]-h[:,3,:3],axis=-1))
    plot(series,720).save('runs/guidance/encounter.png')
    pipe = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1600x900','-r','18','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
            '-movflags','+faststart','runs/guidance/Coast.mp4'],stdin=subprocess.PIPE)
    for k in [0]*36+list(range(0,720,2))+[720]*90:
        pipe.stdin.write(plot(series,k).tobytes())
    pipe.stdin.close()
    if pipe.wait(): raise RuntimeError('Video encode failed')

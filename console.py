"""Native playback shell. No web server, remote resources or browser."""
from time import monotonic
from pathlib import Path
from datetime import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
import numpy as np
from scenery import text,WHITE,GRAY,W,H

LABELS = ['Orbit','Fleet','Tracker','Imaging','Phase','Recovery']


class Player:
    def __init__(self,v):
        self.v = v
        self.t,self.view,self.rate = 0.,0,120
        self.playing,self.auto = True,True
        self.drag = None
        self.last = monotonic()
        self.fig = plt.figure(figsize=(13.6,8.5),facecolor='#080808')
        self.fig.canvas.manager.set_window_title('Murmuration   /   Flight replay')
        self.ax = self.fig.add_axes([0,0,1,1])
        self.ax.set_axis_off()
        self.artist = self.ax.imshow(self.frame(),interpolation='bilinear',origin='upper')
        self.timer = self.fig.canvas.new_timer(interval=40)
        self.timer.add_callback(self.tick)
        for ev,fn in [('key_press_event',self.key),('button_press_event',self.press),
                      ('motion_notify_event',self.move),('scroll_event',self.scroll),
                      ('button_release_event',self.release)]:
            self.fig.canvas.mpl_connect(ev,fn)

    def frame(self):
        img = Image.new('RGB',(W,1000),'#0e0e0e')
        img.paste(self.v.draw(self.view,self.t))
        d = ImageDraw.Draw(img)
        buttons = [('Pause' if self.playing else 'Play',self.playing)]
        buttons += [(f'{i+1}  {label}',self.view==i) for i,label in enumerate(LABELS)]
        buttons += [('Auto',self.auto),(f'{self.rate}x',False),('Reset',False)]
        d.line((48,895,1552,895),fill='#555555',width=2)
        x = 48+1504*self.t/self.v.m.duration
        d.line((48,895,x,895),fill=WHITE,width=2)
        d.ellipse((x-4,891,x+4,899),fill=WHITE)
        for i,(label,on) in enumerate(buttons):
            x = 114+152*i
            if on:
                d.line((x-28,950,x+28,950),fill=WHITE,width=1)
            text(d,x,929,label,18,WHITE if on else GRAY,'regular','mm')
        text(d,48,978,'Drag to rotate     Scroll to zoom     L  Baselines     N  Next telescope     S  Save frame',15,GRAY,'mono')
        return img

    def redraw(self):
        self.artist.set_data(self.frame())
        self.fig.canvas.draw_idle()

    def tick(self):
        now = monotonic()
        if self.playing:
            self.t = min(self.t+min(.3,now-self.last)*self.rate,self.v.m.duration)
            if self.auto:
                new = int(np.searchsorted([900,3300,4500,5580,6300],self.t,side='right'))
                if new!=self.view:
                    self.home()
                    self.view = new
            if self.t>=self.v.m.duration: self.playing = False
            self.redraw()
        self.last = now

    def home(self):
        self.v.yaw = self.v.elevation = 0.
        self.v.zoom = 1.

    def command(self,i):
        if i==0:
            if self.t>=self.v.m.duration: self.t = 0.
            self.playing = not self.playing
            self.last = monotonic()
        elif i<=6:
            self.view,self.auto = i-1,False
            self.home()
        elif i==7:
            self.auto = not self.auto
        elif i==8:
            self.rate = {120:240,240:480,480:1,1:30,30:120}[self.rate]
        elif i==9:
            self.home()
            self.t,self.view,self.playing,self.auto = 0.,0,False,True
            self.v.follow,self.v.links = 0,True
        self.redraw()

    def key(self,event):
        key = event.key
        if key in list('123456'): return self.command(int(key))
        if key==' ': return self.command(0)
        if key=='r': return self.command(9)
        if key=='l': self.v.links = not self.v.links
        if key=='n': self.v.follow = (self.v.follow+1)%8
        if key in ('left','right'):
            self.playing = False
            self.t = float(np.clip(self.t+(90 if key=='right' else -90),0,self.v.m.duration))
        if key=='s':
            name = datetime.now().strftime('frame-%Y%m%d-%H%M%S-%f.png')
            self.v.draw(self.view,self.t).save(Path('runs')/name)
            print('Saved',name,flush=True)
        self.redraw()

    def press(self,event):
        if event.xdata is None: return
        x,y = event.xdata,event.ydata
        if 909<=y<=950 and 45<=x<1565:
            return self.command(int((x-45)//152))
        if 882<=y<=907:
            self.drag = 'seek'
            self.playing = False
            self.move(event)
        elif self.view<2 and y<776:
            self.drag = (x,y,self.v.yaw,self.v.elevation)

    def move(self,event):
        if self.drag is None or event.xdata is None: return
        if self.drag=='seek':
            self.t = float(np.clip((event.xdata-48)/1504,0,1)*self.v.m.duration)
        else:
            x,y,a,b = self.drag
            self.v.yaw = a+(event.xdata-x)/240
            self.v.elevation = float(np.clip(b+(event.ydata-y)/450,-.8,1.1))
        self.redraw()

    def release(self,event):
        self.drag = None

    def scroll(self,event):
        if self.view<3:
            self.v.zoom = float(np.clip(self.v.zoom*1.1**event.step,.55,2.1))
            self.redraw()


def launch(viewer):
    if mpl.get_backend().lower() in ('agg','pdf','svg','ps','cairo','template'):
        raise RuntimeError('A desktop Matplotlib backend is required for interactive replay')
    mpl.rcParams['toolbar'] = 'None'
    for k in list(mpl.rcParams):
        if k.startswith('keymap.') and k!='keymap.quit':
            mpl.rcParams[k] = []
    player = Player(viewer)
    player.last = monotonic()
    player.timer.start()
    plt.show()

"""Release 91000. Only completed exposures enter the evolving sky estimates."""
import subprocess
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp
import instrument as I
import dynamics as D
from local_flock import SCIENCE
from flight import stamp, INK
from scenery import Camera, space, text, W, H, GRAY
from spacecraft import fleet, geometry
from planning_images import observe, restored, reconstruct, HALF_CROP_PIX
from planning_study import CUT, CACHE, ROOT, STARTS, WIDTH_SCALE, RADII_ARCSEC, POLICIES, observing

FPS = 24
FRAMES_PER_STEP = 7
HOLD_FRAMES = 48
MESH_SCALE = 13.
RADIUS_ARCSEC = RADII_ARCSEC[1]
VIEWPORT_PX = 880
SIDE_PX = 275
MAX_NORM = .1
LABELS = ('Truth','One burn','Two burns','Central search')


def sky_tile(brightness,limit=MAX_NORM):
    """Common linear intensity window for all unit-L2 sky maps."""
    pixels = np.uint8(255*np.clip(brightness[::-1]/limit,0,1))
    return Image.fromarray(pixels).resize((SIDE_PX,SIDE_PX),Image.Resampling.BICUBIC).convert('RGB')


def render():
    indices = np.arange(len(POLICIES))*len(STARTS)
    with np.load(CACHE/f'{RADIUS_ARCSEC}.npz') as archive:
        orbit,commands,gains,attitude = (archive[key][indices] for key in ('orbit','commands','gains','attitude'))
    counts = observing(commands)[:,CUT:].sum(-1).cumsum(1)
    spectra = [observe(o,u,g,STARTS.start,RADIUS_ARCSEC) for o,u,g in zip(orbit,commands,gains,strict=True)]
    truth = restored(I.lens(RADIUS_ARCSEC*I.ARC,WIDTH_SCALE))
    def verify(j,estimate):
        with np.load(CACHE/f'{RADIUS_ARCSEC}-{POLICIES[j]}.npz') as saved:
            np.testing.assert_allclose(estimate,saved['reconstruction'],atol=1e-10)
    replay(orbit[:,CUT:],attitude,counts,spectra,truth,verify,LABELS,STARTS.start,
           'Two burns',CACHE/'Aperture.mp4',ROOT/'Aperture')


def replay(orbit,attitude,counts,spectra,truth,verify,labels,start,controller,master,destination,*,reconstructors=None,limit=MAX_NORM,sample_label="pair samples"):
    """Track the second flight, comparing synchronized quiet integrations."""
    epoch_sec = D.DT*np.arange(CUT,D.STEPS+1)
    path = CubicHermiteSpline(epoch_sec,orbit[1,:,:,:3],orbit[1,:,:,3:6])
    rotations = [Slerp(epoch_sec,Rotation.from_quat(attitude[1,:,i,[1,2,3,0]].T))
                 for i in range(D.N)]
    tiles = [sky_tile(truth,limit)]+[Image.new('RGB',(SIDE_PX,SIDE_PX),INK) for _ in spectra]
    if reconstructors is None:
        reconstructors = [reconstruct]*len(spectra)
    final_frame = FRAMES_PER_STEP*(D.STEPS-CUT)
    vertices = geometry(False)[0]*MESH_SCALE
    encoder = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(master)],stdin=subprocess.PIPE)
    with encoder.stdin as video:
        for frame in range(final_frame+HOLD_FRAMES):
            elapsed = min(frame,final_frame)
            met_sec = epoch_sec[0]+elapsed*D.DT/FRAMES_PER_STEP
            step = elapsed//FRAMES_PER_STEP
            if frame==elapsed and step and elapsed%FRAMES_PER_STEP==0 and SCIENCE[CUT+step-1] and counts[1,step-1]:
                for j,(uv,vis) in enumerate(spectra):
                    end = counts[j,step-1]
                    estimate = restored(reconstructors[j](uv[:end],vis[:end]))
                    tiles[j+1] = sky_tile(estimate,limit)
                    if frame==final_frame:
                        verify(j,estimate)
            if len(spectra)==2 and elapsed%FRAMES_PER_STEP==0 and frame==elapsed:
                tiles = tiles[:3]+[sky_tile(restored(I.dirty(*[axis[:counts[1,step-1]] for axis in spectra[1]])),limit)
                                   if step and counts[1,step-1] else Image.new('RGB',(SIDE_PX,SIDE_PX),INK)]
            trail = path(np.linspace(max(epoch_sec[0],met_sec-1200),met_sec,48))
            trail -= trail.mean(1,keepdims=True)
            axes = np.stack([rotation(met_sec).as_matrix() for rotation in rotations])
            az = .35+elapsed/430
            eye = 4750*np.array([.6*np.cos(az),.6*np.sin(az),.8])
            camera = Camera(eye,np.zeros(3),1590,(438,393))
            hull = trail[-1,:,None,None,:]+vertices[None]@axes[:,None].swapaxes(-2,-1)
            pixels,depth = camera.project(hull)
            if depth.min()<=0 or pixels.min()<0 or (pixels>=[VIEWPORT_PX,790]).any():
                raise ValueError(f'Clipped spacecraft at MET {met_sec} s')
            scene = space(camera)
            pen = ImageDraw.Draw(scene)
            for track in camera.project(trail)[0].swapaxes(0,1):
                pen.line([tuple(xy) for xy in track],fill='#759dbc',width=2)
            scene = fleet(scene,camera,trail[-1],MESH_SCALE,body_to_inertial=axes)
            scene.paste(INK,(VIEWPORT_PX,0,W,H))
            pen = ImageDraw.Draw(scene)
            for j,sky in enumerate(tiles):
                x,y = 921+(j%2)*334,84+(j//2)*354
                text(pen,x,y-26,labels[j],22)
                scene.paste(sky,(x,y))
            span_arcsec = (2*HALF_CROP_PIX+1)*I.DX/I.ARC
            bar_px = round(.5*SIDE_PX/span_arcsec)
            pen.line((922,752,922+bar_px,752),fill=GRAY,width=3)
            text(pen,936+bar_px,752,'0.5 arcsec',16,GRAY,'mono')
            text(pen,1530,752,f'0–{limit:.2f}   unit L2',16,GRAY,'mono','rm')
            samples = counts[1,step-1] if step else 0
            stamp(pen,met_sec,f'{controller}    /    8 spacecraft',f'Mesh scale ×{MESH_SCALE:g}    /    Start {start}',
                  f'{samples} {sample_label}')
            if frame==final_frame:
                scene.save(destination.with_suffix('.png'))
            video.write(scene.tobytes())
    if encoder.wait():
        raise RuntimeError('Encoder failed')
    print('Verified all meshes and final maps',samples)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(master),'-vf','scale=960:540',
                    '-crf','26','-movflags','+faststart',str(destination.with_suffix('.mp4'))],check=True)


if __name__=='__main__':
    render()

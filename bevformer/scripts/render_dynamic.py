"""Render cached BEVFormer predictions as six-camera + BEV MP4, without inference."""
from pathlib import Path
import sys,subprocess,json,time,hashlib,math,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.tools'))
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont
DATA=ROOT/'data/video_val'
OUT=ROOT/'results/dynamic'
ORDER=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
EDGES=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
GREEN=(70,220,100);ORANGE=(255,160,45);BG=(19,24,32);FG=(231,235,241)
FONT_PATH=Path('C:/Windows/Fonts/arial.ttf')
def font(size):return ImageFont.truetype(str(FONT_PATH),size) if FONT_PATH.exists() else ImageFont.load_default()
F11=font(11);F18=font(18);F21=font(21);F27=font(27)
def rotation(q):
    q=np.asarray(q,dtype=np.float64);q=q/np.linalg.norm(q);w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def corners(box):
    w,l,h=box['size']
    points=np.array([[l/2]*4+[-l/2]*4,[w/2,-w/2,-w/2,w/2,w/2,-w/2,-w/2,w/2],
        [h/2,h/2,-h/2,-h/2,h/2,h/2,-h/2,-h/2]])
    return rotation(box['rotation'])@points+np.asarray(box['translation'])[:,None]
def clip_line(a,b,w,h):
    x0,y0=a;x1,y1=b;dx=x1-x0;dy=y1-y0;low=0.;high=1.
    for p,q in [(-dx,x0),(dx,w-1-x0),(-dy,y0),(dy,h-1-y0)]:
        if abs(p)<1e-12:
            if q<0:return None
        else:
            t=q/p
            if p<0:low=max(low,t)
            else:high=min(high,t)
            if low>high:return None
    return ((float(x0+low*dx),float(y0+low*dy)),(float(x0+high*dx),float(y0+high*dy)))
def camera_image(camera,objects):
    source=DATA/camera['image']
    with Image.open(source) as raw:
        sw=640/raw.width;sh=360/raw.height
        image=raw.convert('RGB').resize((640,360),getattr(Image,'Resampling',Image).LANCZOS)
    draw=ImageDraw.Draw(image)
    egoR=rotation(camera['ego_rotation']);camR=rotation(camera['sensor_rotation'])
    center=egoR@np.asarray(camera['sensor_translation'])+np.asarray(camera['ego_translation'])
    world_to_cam=(egoR@camR).T
    K=np.asarray(camera['intrinsic'],dtype=float).copy();K[0]*=sw;K[1]*=sh
    for box,points,color,is_pred in objects:
        points=world_to_cam@(points-center[:,None]);visible=False
        for ia,ib in EDGES:
            a=points[:,ia].copy();b=points[:,ib].copy()
            if a[2]<.2 and b[2]<.2:continue
            if a[2]<.2:a=a+(b-a)*((.2-a[2])/(b[2]-a[2]))
            if b[2]<.2:b=b+(a-b)*((.2-b[2])/(a[2]-b[2]))
            u=K@a;v=K@b
            segment=clip_line(u[:2]/u[2],v[:2]/v[2],640,360)
            if segment:draw.line(segment,fill=color,width=2 if is_pred else 1);visible=True
        center_camera=points.mean(axis=1)
        if visible and is_pred and center_camera[2]>.2:
            p=K@center_camera;p=p[:2]/p[2]
            if 0<=p[0]<640 and 0<=p[1]<360:
                label=box['name'].replace('construction_vehicle','construction')+' %.2f'%box['score']
                draw.text((int(p[0]),int(p[1])),label,font=F11,fill=color,stroke_width=1,stroke_fill=(15,15,15))
    return image
def bev_image(frame,objects):
    image=Image.new('RGB',(560,560),(23,32,44));draw=ImageDraw.Draw(image)
    def point(x,y):return ((x+40)*7,(60-y)*7)
    for x in range(-40,41,10):draw.line([point(x,-20),point(x,60)],fill=(48,60,75),width=1)
    for y in range(-20,61,10):draw.line([point(-40,y),point(40,y)],fill=(48,60,75),width=1)
    egoR=rotation(frame['ego_pose']['rotation']);egoT=np.asarray(frame['ego_pose']['translation'])
    for box,global_points,color,is_pred in objects:
        points=egoR.T@(global_points-egoT[:,None])
        foot=points[:,[2,3,7,6,2]]
        pixels=[point(-foot[1,i],foot[0,i]) for i in range(5)]
        for a,b in zip(pixels[:-1],pixels[1:]):
            segment=clip_line(a,b,560,560)
            if segment:draw.line(segment,fill=color,width=2 if is_pred else 1)
        if is_pred:
            center=points.mean(axis=1);front=points[:,:4].mean(axis=1)
            segment=clip_line(point(-center[1],center[0]),point(-front[1],front[0]),560,560)
            if segment:draw.line(segment,fill=color,width=2)
    x,y=point(0,0);draw.polygon([(x,y-10),(x-6,y+8),(x+6,y+8)],fill=(246,248,252))
    return image
def frame_image(scene,frame,run,epoch):
    image=Image.new('RGB',(2560,896),BG);draw=ImageDraw.Draw(image)
    t=(frame['timestamp']-scene['frames'][0]['timestamp'])/1e6
    draw.text((14,15),'%s | frame %02d/%02d | t = %.1f s'%(scene['name'],frame['index']+1,len(scene['frames']),t),font=F27,fill=FG)
    draw.text((1000,19),'BEVFormer-Small | run %03d | best epoch %02d'%(run,epoch),font=F21,fill=FG)
    objects=[(b,corners(b),GREEN,False) for b in frame['ground_truth']]
    objects += [(b,corners(b),ORANGE,True) for b in frame['predictions']]
    for i,channel in enumerate(ORDER):
        x=(i%3)*640;y=64+(i//3)*392
        draw.text((x+12,y+5),channel,font=F21,fill=FG)
        image.paste(camera_image(frame['cameras'][channel],objects),(x,y+32))
    draw.line([(1920,64),(1920,848)],fill=(85,98,117),width=2)
    draw.text((1960,78),'BEV - TOP VIEW',font=F27,fill=FG)
    draw.text((1960,116),'Ego vehicle points forward (up)',font=F18,fill=(170,182,198))
    image.paste(bev_image(frame,objects),(1960,150))
    for value in [-40,-20,0,20,40]:
        draw.text((1960+(value+40)*7-12,717),str(value),font=F18,fill=(170,182,198))
    draw.text((2160,746),'Right (m)',font=F21,fill=FG)
    draw.text((1960,780),'Forward range: -20 to 60 m',font=F18,fill=FG)
    draw.text((1960,810),'Prediction boxes: %d'%len(frame['predictions']),font=F18,fill=ORANGE)
    draw.text((14,865),'GREEN: ground truth    ORANGE: prediction    Source: 2 Hz keyframes    Score >= 0.25    Offline replay',font=F21,fill=FG)
    return image
def main():
    manifest=json.loads((DATA/'manifest.json').read_text());OUT.mkdir(parents=True,exist_ok=True)
    tmp=ROOT/'tmp/video';tmp.mkdir(parents=True,exist_ok=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    assert str(Path(ffmpeg).resolve()).lower().startswith(str(ROOT.resolve()).lower()),ffmpeg
    report=dict(model='BEVFormer-Small',run=manifest['run'],epoch=manifest['epoch'],score_threshold=.25,
        source_keyframe_hz=2,encoded_fps=2,training_performed=False,inference_performed=False,gpu_used=False,
        width=2560,height=896,codec='H.264',videos=[])
    for scene in manifest['scenes']:
        start=time.perf_counter();name=scene['name'];pending=tmp/(name+'.mp4.part');output=OUT/(name+'_six_cameras_bev.mp4')
        command=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24',
            '-s','2560x896','-r','2','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20',
            '-pix_fmt','yuv420p','-movflags','+faststart','-threads','2','-f','mp4',str(pending)]
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        try:
            for i,frame in enumerate(scene['frames']):
                image=frame_image(scene,frame,manifest['run'],manifest['epoch'])
                process.stdin.write(image.tobytes())
                if i==len(scene['frames'])//2:image.save(OUT/(name+'_preview.jpg'),quality=94)
                if (i+1)%10==0:print('RENDERED',name,i+1,'/',len(scene['frames']),flush=True)
            process.stdin.close()
            error=process.stderr.read().decode(errors='replace');code=process.wait()
            if code:raise RuntimeError(error)
        except Exception:
            if process.poll() is None:process.kill();process.wait()
            raise
        count,seconds=imageio_ffmpeg.count_frames_and_secs(str(pending))
        assert count==len(scene['frames']),(count,len(scene['frames']))
        assert abs(seconds-count/2)<=.51,(seconds,count/2)
        os.replace(pending,output)
        h=hashlib.sha256()
        with output.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        entry=dict(scene=name,keyframes=count,duration_seconds=seconds,bytes=output.stat().st_size,
            sha256=h.hexdigest(),render_seconds=time.perf_counter()-start,output=str(output.relative_to(ROOT)))
        report['videos'].append(entry)
        (ROOT/'reports/dynamic_video.json').write_text(json.dumps(report,indent=2))
        print('VIDEO VERIFIED',json.dumps(entry),flush=True)
    (OUT/'README.md').write_text('Two validation-scene replays from saved run001 epoch02 predictions. Six camera views and ego-centered BEV. Green: ground truth; orange: prediction. 2 Hz source keyframes and 2 fps encoded video. No tracking IDs, retraining, or new inference. Playback rate is not an inference FPS measurement.\n')
    print('DYNAMIC VIDEOS COMPLETE',flush=True)
if __name__=='__main__':main()

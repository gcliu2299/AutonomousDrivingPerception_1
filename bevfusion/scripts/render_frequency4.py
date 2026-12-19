"""Render actual 4Hz detections and original-rate RGB with past-only box propagation."""
import sys,json,copy,time,subprocess,hashlib,os,bisect,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'bevformer'
sys.path.insert(0,str(BASE/'scripts'))
import render_dynamic as renderer
import numpy as np
from PIL import ImageDraw
import imageio_ffmpeg
OUT=ROOT/'results/frequency4';DATA=ROOT/'data/frequency4/frames'

class PastOnlyTracks:
    def __init__(self):self.states=[];self.next_id=1
    def update(self,boxes,t):
        unused=set(range(len(self.states)));new=[]
        for box in sorted(boxes,key=lambda b:-b['score']):
            b=copy.deepcopy(box);candidates=[]
            for j in unused:
                old=self.states[j]
                if old['name']!=b['name']:continue
                expected=np.array(old['translation'][:2])+np.array(old['velocity'])*(t-old['detected_at'])/1e6
                distance=float(np.linalg.norm(expected-np.array(b['translation'][:2])))
                gate=1.5 if b['name']=='pedestrian' else 4.0
                if distance<=gate:candidates.append((distance,j))
            if candidates:
                _,j=min(candidates);b['track_id']=self.states[j]['track_id'];unused.remove(j)
            else:b['track_id']=self.next_id;self.next_id+=1
            b['detected_at']=t;new.append(b)
        self.states=new
    def at(self,t):
        output=[]
        for box in self.states:
            assert box['detected_at']<=t
            b=copy.deepcopy(box);dt=(t-b['detected_at'])/1e6
            b['translation'][:2]=(np.array(b['translation'][:2])+np.array(b['velocity'])*dt).tolist()
            output.append(b)
        return output


# Arrows use model-estimated global XY velocity, never GT or future observations.
MIN_ARROW_SPEED = 0.5
ARROW_HORIZON = 0.5
BASE_CAMERA_IMAGE = renderer.camera_image

def moving_velocity(box):
    velocity=np.asarray(box.get('velocity',[0.,0.]),dtype=float)
    if box['name'] in ['barrier','traffic_cone'] or not np.isfinite(velocity).all():return None
    speed=float(np.linalg.norm(velocity))
    return (np.array([velocity[0],velocity[1],0.]),speed) if speed>=MIN_ARROW_SPEED else None

def small_arrow(draw,start,end,color,max_pixels):
    start=np.asarray(start,dtype=float);delta=np.asarray(end,dtype=float)-start
    length=float(np.linalg.norm(delta))
    if length<5:return None
    delta*=min(1.,max_pixels/length);end=start+delta;unit=delta/np.linalg.norm(delta)
    normal=np.array([-unit[1],unit[0]])
    points=[tuple(end-unit*5+normal*3),tuple(end),tuple(end-unit*5-normal*3)]
    draw.line([tuple(start),tuple(end)],fill=(30,25,20),width=4)
    draw.line(points,fill=(30,25,20),width=4)
    draw.line([tuple(start),tuple(end)],fill=color,width=2)
    draw.line(points,fill=color,width=2)
    return end

def camera_with_velocity(camera,objects):
    image=BASE_CAMERA_IMAGE(camera,objects);draw=ImageDraw.Draw(image)
    egoR=renderer.rotation(camera['ego_rotation']);camR=renderer.rotation(camera['sensor_rotation'])
    center=egoR@np.asarray(camera['sensor_translation'])+np.asarray(camera['ego_translation'])
    world_to_cam=(egoR@camR).T
    K=np.asarray(camera['intrinsic'],dtype=float)
    for box,_,color,is_pred in objects:
        motion=moving_velocity(box)
        if not is_pred or motion is None:continue
        velocity,speed=motion
        # Bottom face of the predicted 3D box provides the local ground anchor.
        foot=np.asarray(box['translation'])-renderer.rotation(box['rotation'])[:,2]*box['size'][2]/2
        points=world_to_cam@(np.stack([foot,foot+velocity*ARROW_HORIZON],axis=1)-center[:,None])
        if np.any(points[2]<.2):continue
        uv=K@points;uv=(uv[:2]/uv[2]).T
        if not(0<=uv[0,0]<640 and 0<=uv[0,1]<360):continue
        segment=renderer.clip_line(uv[0],uv[1],640,360)
        if not segment:continue
        end=small_arrow(draw,*segment,color,45)
        if end is not None and 0<=end[0]<585 and 15<=end[1]<355:
            draw.text((int(end[0])+3,int(end[1])-13),'%.1f m/s'%speed,font=renderer.F11,fill=color,stroke_width=1,stroke_fill=(20,20,20))
    return image

renderer.camera_image=camera_with_velocity

def bev_velocity(image,frame,color):
    draw=ImageDraw.Draw(image);R=renderer.rotation(frame['ego_pose']['rotation']);T=np.asarray(frame['ego_pose']['translation'])
    for box in frame['predictions']:
        motion=moving_velocity(box)
        if motion is None:continue
        velocity,speed=motion;position=R.T@(np.asarray(box['translation'])-T);v=R.T@velocity
        start=np.array([(-position[1]+40)*7,(60-position[0])*7])
        if not(0<=start[0]<560 and 0<=start[1]<560):continue
        end=start+np.array([-v[1],-v[0]])*ARROW_HORIZON*7
        segment=renderer.clip_line(start,end,560,560)
        if not segment:continue
        offset=np.array([1960,150]);end=small_arrow(draw,np.array(segment[0])+offset,np.array(segment[1])+offset,color,45)
        if end is not None and end[0]<2470 and end[1]>165:
            draw.text((int(end[0])+4,int(end[1])-13),'%.1f m/s'%speed,font=renderer.F11,fill=color,stroke_width=1,stroke_fill=(20,20,20))


def encode(scene,frames,fps,kind,predictions):
    out=OUT/(scene['name']+'_'+kind+'.mp4');pending=ROOT/'tmp/video'/(scene['name']+'_'+kind+'.mp4.part');pending.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    proc=subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','2560x896','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart','-f','mp4',str(pending)],stdin=subprocess.PIPE,stderr=subprocess.PIPE,stdout=subprocess.DEVNULL)
    view=dict(scene);view['frames']=frames
    events=scene['detection_frames'];event_index=0;tracker=PastOnlyTracks();max_future=0;ages=[];box_compute_ms=[];started=time.perf_counter()
    try:
        for index,original in enumerate(frames):
            frame=copy.deepcopy(original);frame['index']=index;t=frame['timestamp'];updated=False;box_started=time.perf_counter()
            if kind=='detections_4hz':
                frame['predictions']=predictions[frame['token']];age=0;updated=True
            else:
                while event_index<len(events) and events[event_index]['timestamp']<=t:
                    e=events[event_index];tracker.update(predictions[e['token']],e['timestamp']);event_index+=1;updated=True
                assert event_index>0
                frame['predictions']=tracker.at(t)
                age=(t-events[event_index-1]['timestamp'])/1000
                max_future=max(max_future,events[event_index-1]['timestamp']-t)
            for camera in frame['cameras'].values():assert camera['timestamp']<=t
            ages.append(age);box_compute_ms.append((time.perf_counter()-box_started)*1000)
            renderer.ORANGE=(255,160,45) if kind=='detections_4hz' or updated else (255,180,85)
            image=renderer.frame_image(view,frame,0,0);bev_velocity(image,frame,renderer.ORANGE);draw=ImageDraw.Draw(image)
            draw.rectangle((990,0,2559,60),fill=renderer.BG)
            state='DETECTION UPDATE' if updated else 'PAST-ONLY PREDICTION'
            draw.text((1000,19),'BEVFusion | 4 Hz detection'+(' | past-only box prediction' if kind!='detections_4hz' else ''),font=renderer.F21,fill=renderer.FG)
            draw.rectangle((0,850,2559,895),fill=renderer.BG)
            footer=('Real 4 Hz inference frames | Arrows: model velocity (m/s) | No GT overlay | Offline replay' if kind=='detections_4hz' else 'Real RGB %.2f FPS | Darker orange: detection | Lighter orange: prediction | Detection age %.0f ms | Arrows: velocity (m/s) | Offline replay'%(fps,age))
            draw.text((14,865),footer,font=renderer.F21,fill=renderer.FG)
            proc.stdin.write(image.tobytes())
            if index==len(frames)//2:image.save(OUT/(scene['name']+'_'+kind+'_preview.jpg'),quality=93)
            if (index+1)%50==0:print('RENDER',scene['name'],kind,index+1,'/',len(frames),flush=True)
        proc.stdin.close();err=proc.stderr.read().decode(errors='replace');code=proc.wait()
        if code:raise RuntimeError(err)
    except Exception:
        if proc.poll() is None:proc.kill();proc.wait()
        raise
    count,seconds=imageio_ffmpeg.count_frames_and_secs(str(pending));assert count==len(frames)
    assert abs(seconds-count/fps)<.15
    os.replace(pending,out)
    result=dict(scene=scene['name'],kind=kind,frames=count,encoded_fps=fps,seconds=seconds,bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),render_seconds=time.perf_counter()-started,future_detection_used=False,max_detection_timestamp_ahead_us=max_future,mean_box_source_age_ms=float(np.mean(ages)),max_box_source_age_ms=max(ages),box_update_compute_ms=dict(median=float(np.median(box_compute_ms)),p95=float(np.percentile(box_compute_ms,95)),mean=float(np.mean(box_compute_ms))),path=str(out.relative_to(ROOT)))
    print('VERIFIED',json.dumps(result),flush=True);return result

def main():
    OUT.mkdir(exist_ok=True);renderer.DATA=DATA
    manifest=json.loads((DATA/'manifest.json').read_text())
    predictions=json.loads((OUT/'detections.json').read_text())['results']
    original_meta=json.loads((ROOT/'data/frequency4/meta/sample_data.json').read_text())
    sizes={x['filename']:(x['width'],x['height']) for x in original_meta if x['filename'].endswith('.jpg')}
    # The bundle stores resized real camera frames. Scale intrinsics only for drawing.
    for scene in manifest['scenes']:
        for frame in scene['frames']+scene['detection_frames']:
            for camera in frame['cameras'].values():
                w,h=sizes[camera['image'][len('images/'):]]
                k=np.array(camera['intrinsic'],dtype=float);k[0]*=640/w;k[1]*=360/h;camera['intrinsic']=k.tolist()
    r=dict(status='rendering',algorithm='Constant global-XY velocity from latest model detection; class-gated nearest-neighbor association at detection updates; size/orientation held between detections; current/past ego poses for camera projection.',future_detections_used=False,generated_rgb_frames=0,training_started=False,gt_used=False,live_end_to_end_not_benchmarked=True,videos=[])
    smooth_only='--smooth-only' in sys.argv
    if smooth_only:
        previous=json.loads((ROOT/'reports/frequency4_video.json').read_text(encoding='utf-8'))
        r['videos']=[v for v in previous['videos'] if v['kind']=='detections_4hz']
    r['appearance']=dict(detection_rgb=[255,160,45],prediction_rgb=[255,180,85],static_header=True,velocity_arrows=dict(camera_ground=True,bev=True,min_speed_mps=MIN_ARROW_SPEED,horizon_seconds=ARROW_HORIZON,max_length_pixels=45,units="m/s"))
    for scene in manifest['scenes']:
        if not smooth_only:r['videos'].append(encode(scene,scene['detection_frames'],4,'detections_4hz',predictions))
        r['videos'].append(encode(scene,scene['frames'],scene['actual_camera_rate_hz'],'causal_boxes_source_fps',predictions))
        (ROOT/'reports/frequency4_video.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    r['status']='passed';(ROOT/'reports/frequency4_video.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
if __name__=='__main__':main()

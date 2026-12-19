"""Prepare genuine ~12Hz camera frames and causal 4Hz camera+LiDAR inputs."""
import os,sys,json,time,bisect,tarfile,zipfile,io,subprocess,shutil,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'bevformer';DATA=ROOT/'data/nuscenes';OUT=ROOT/'data/frequency4';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'runtime'));os.chdir(ROOT/'runtime')
REPORT=ROOT/'reports/frequency4_prepare.json'
r=dict(status='preparing',training_started=False,future_sensor_frames_used=False)
def save():REPORT.write_text(json.dumps(r,indent=2));print(r['status'],flush=True)
def table(n):return json.loads((DATA/'v1.0-mini'/(n+'.json')).read_text())
def remaining():return min(40_000_000_000-int(subprocess.check_output(['du','-sb','/workspace']).split()[0]),shutil.disk_usage('/workspace').free)
def main():
 from PIL import Image
 scenes=[x for x in table('scene') if x['name'] in ['scene-0103','scene-0916']]
 samples={x['token']:x for x in table('sample')};sds={x['token']:x for x in table('sample_data')};cal={x['token']:x for x in table('calibrated_sensor')};sensors={x['token']:x['channel'] for x in table('sensor')};poses={x['token']:x for x in table('ego_pose')}
 channels=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
 raw_needed=set();thumb_needed={};manifest=dict(detection_hz=4,source='real camera sample_data, no generated RGB',causal=True,scenes=[]);fake=[]
 for scene in scenes:
  streams={ch:[] for ch in channels+['LIDAR_TOP']}
  for x in sds.values():
   ch=sensors[cal[x['calibrated_sensor_token']]['sensor_token']]
   if ch in streams and samples[x['sample_token']]['scene_token']==scene['token']:streams[ch].append(x)
  for a in streams.values():a.sort(key=lambda x:x['timestamp'])
  stamps={ch:[x['timestamp'] for x in a] for ch,a in streams.items()}
  start=max(a[0]['timestamp'] for a in streams.values());end=min(a[-1]['timestamp'] for a in streams.values())
  def previous(ch,t):
   index=bisect.bisect_right(stamps[ch],t)-1
   assert index>=0
   return streams[ch][index]
  def frame(t,index,lidar=None):
   lidar=lidar or previous('LIDAR_TOP',t);pose=poses[lidar['ego_pose_token']]
   f=dict(index=index,timestamp=t,token=lidar['token'],ego_pose=dict(translation=pose['translation'],rotation=pose['rotation']),ground_truth=[],predictions=[],cameras={})
   for ch in channels:
    sd=previous(ch,t);cs=cal[sd['calibrated_sensor_token']];ep=poses[sd['ego_pose_token']]
    image='images/'+sd['filename']
    thumb_needed[sd['filename']]=image
    f['cameras'][ch]=dict(image=image,intrinsic=cs['camera_intrinsic'],sensor_translation=cs['translation'],sensor_rotation=cs['rotation'],ego_translation=ep['translation'],ego_rotation=ep['rotation'],timestamp=sd['timestamp'])
    assert sd['timestamp']<=t
   return f
  det=[];n=0
  # Select LiDAR at or before each 250ms requested time; never select a future sample.
  while start+n*250000<=end:
   target=start+n*250000;lidar=previous('LIDAR_TOP',target)
   if min(stamps[ch][0] for ch in channels)<=lidar['timestamp'] and all(stamps[ch][0]<=lidar['timestamp'] for ch in channels):
    f=frame(lidar['timestamp'],len(det),lidar);f['scheduled_timestamp']=target;det.append(f)
    selected={ch:previous(ch,lidar['timestamp'])['token'] for ch in channels};selected['LIDAR_TOP']=lidar['token']
    fake.append(dict(token=lidar['token'],scene_token=scene['token'],timestamp=lidar['timestamp'],data=selected,anns=[]))
    for ch in channels:raw_needed.add(sds[selected[ch]]['filename'])
    cursor=lidar
    for j in range(10):
     raw_needed.add(cursor['filename'])
     if not cursor['prev']:break
     cursor=sds[cursor['prev']]
   n+=1
  assert det
  video=[frame(sd['timestamp'],i) for i,sd in enumerate(streams['CAM_FRONT']) if det[0]['timestamp']<=sd['timestamp']<=end]
  for i,f in enumerate(video):f['index']=i
  duration=(video[-1]['timestamp']-video[0]['timestamp'])/1e6
  manifest['scenes'].append(dict(name=scene['name'],description=scene['description'],frames=video,detection_frames=det,actual_camera_rate_hz=(len(video)-1)/duration))
 r.update(status='extracting_selected_existing_archive',storage_remaining_before=remaining(),render_camera_files=len(thumb_needed),inference_raw_files=len(raw_needed),scenes={s['name']:dict(detections=len(s['detection_frames']),camera_frames=len(s['frames']),camera_rate=s['actual_camera_rate_hz']) for s in manifest['scenes']});save()
 if r['storage_remaining_before']<5_000_000_000:raise RuntimeError('Below 5GB storage floor')
 archive=BASE/'data/raw/v1.0-mini.tgz';bundle=ROOT/'cache/frequency4_cameras.zip';bundle.parent.mkdir(exist_ok=True)
 found_raw=set();found_thumb=set();written=0;pending=bundle.with_suffix('.zip.part')
 with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_STORED) as z:
  with tarfile.open(str(archive),'r|gz') as tar:
   for member in tar:
    name=member.name.lstrip('./')
    if not member.isfile() or (name not in raw_needed and name not in thumb_needed):continue
    if r['storage_remaining_before']-written-z.fp.tell()-member.size<5_000_000_000:raise RuntimeError('Would cross 5GB storage floor')
    blob=tar.extractfile(member).read()
    if name in raw_needed:
     dest=DATA/name
     if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob);written+=len(blob)
     found_raw.add(name)
    if name in thumb_needed:
     with Image.open(io.BytesIO(blob)) as im:
      im=im.convert('RGB').resize((640,360),Image.LANCZOS);buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=92)
     z.writestr(thumb_needed[name],buffer.getvalue());found_thumb.add(name)
    if len(found_raw)==len(raw_needed) and len(found_thumb)==len(thumb_needed):break
  if found_raw!=raw_needed or found_thumb!=set(thumb_needed):
   raise RuntimeError('Archive lacks needed frames: raw=%d cameras=%d'%(len(raw_needed-found_raw),len(set(thumb_needed)-found_thumb)))
  z.writestr('manifest.json',json.dumps(manifest),compress_type=zipfile.ZIP_DEFLATED)
 pending.replace(bundle)
 (OUT/'manifest.json').write_text(json.dumps(manifest))
 r.update(status='building_calibrated_infos',new_raw_bytes=written,bundle_bytes=bundle.stat().st_size);save()
 import mmcv
 from nuscenes.nuscenes import NuScenes
 from tools.data_converter.nuscenes_converter import _fill_trainval_infos
 nusc=NuScenes(version='v1.0-mini',dataroot=str(DATA),verbose=False)
 class Selection:
  def __init__(self):self.sample=fake
  def __getattr__(self,k):return getattr(nusc,k)
 _,infos=_fill_trainval_infos(Selection(),set(),{s['token'] for s in scenes},test=True,max_sweeps=9)
 assert len(infos)==len(fake)
 mmcv.dump(dict(infos=infos,metadata=dict(version='v1.0-mini')),str(OUT/'nuscenes_infos_4hz.pkl'))
 r.update(status='passed',frames=len(infos),storage_remaining_after=remaining(),bundle=str(bundle),ground_truth_used=False);save()
try:main()
except Exception:r.update(status='failed',error=traceback.format_exc());save();raise

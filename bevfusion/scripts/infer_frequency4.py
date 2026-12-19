"""Infer real 4Hz sensor groups; export velocities for past-only box propagation."""
import sys,time,json,traceback,os,functools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/frequency4_inference.json'
r=dict(status='initializing',training_started=False,future_sensor_frames_used=False,failures=[])
if REPORT.exists():r['failures']=json.loads(REPORT.read_text()).get('failures',[])
def save():REPORT.write_text(json.dumps(r,indent=2));print(r['status'],r.get('completed_frames',0),flush=True)
def main():
 manifest=json.loads((ROOT/'data/frequency4/manifest.json').read_text())
 tokens=[f['token'] for s in manifest['scenes'] for f in s['detection_frames']]
 assert len(set(tokens))==len(tokens)
 source=(ROOT/'scripts/infer_mini.py').read_text().split('    outputs=[];times=[];e2e=[];')[0]
 source=source.replace("name='smoke' if args.limit else 'mini_val_001'","name='frequency4'")
 source=source.replace("info=data/'nuscenes_infos_val.pkl'","info=ROOT/'data/frequency4/nuscenes_infos_4hz.pkl'")
 source=source.replace("pre=json.loads((ROOT/'reports/preflight.json').read_text())","pre={'selected_sample_tokens': tokens}")
 source=source.replace('assert len(dataset)==81','assert len(dataset)==len(tokens)')
 source+='\nexcept Exception:\n    raise\n'
 saved=sys.argv;sys.argv=[str(ROOT/'scripts/infer_mini.py')]
 env=dict(__file__=str(ROOT/'scripts/infer_mini.py'),__name__='frequency4_setup',tokens=tokens)
 exec(compile(source,str(ROOT/'scripts/infer_mini.py'),'exec'),env);sys.argv=saved
 import torch,numpy as np
 from torch.utils.data import DataLoader
 from mmcv.parallel import collate,scatter
 from pyquaternion import Quaternion
 dataset,model=env['dataset'],env['model'];out=ROOT/'results/frequency4';out.mkdir(exist_ok=True)
 # Legacy get_data_info unconditionally requests annotation arrays, even in test mode.
 # Supply empty placeholders only; no real or interpolated annotations enter inference.
 for info in dataset.data_infos:
  info.update(gt_boxes=np.empty((0,7),dtype=np.float32),gt_names=np.array([],dtype=str),gt_velocity=np.empty((0,2),dtype=np.float32),num_lidar_pts=np.array([],dtype=np.int64),valid_flag=np.array([],dtype=bool))
 loader=DataLoader(dataset,batch_size=1,shuffle=False,num_workers=2,prefetch_factor=1,collate_fn=functools.partial(collate,samples_per_gpu=1))
 outputs=[];times=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 with torch.no_grad():
  for i,payload in enumerate(loader):
   batch=scatter(payload,[0])[0];torch.cuda.synchronize();t=time.perf_counter()
   pred=model(**batch);torch.cuda.synchronize();times.append(time.perf_counter()-t);outputs.extend(pred)
   if i%20==0 or i+1==len(dataset):r.update(status='inferencing',completed_frames=i+1);save()
 wall=time.perf_counter()-start
 path=dataset._format_bbox(outputs,jsonfile_prefix=str(out/'raw'))
 raw=json.loads(Path(path).read_text())['results'];visual={}
 for info in dataset.data_infos:
  axis=(Quaternion(info['ego2global_rotation']).rotation_matrix@Quaternion(info['lidar2ego_rotation']).rotation_matrix)[:,2]
  boxes=[]
  for box in raw[info['token']]:
   if box['detection_score']<.25:continue
   velocity=box['velocity']
   assert np.isfinite(velocity).all()
   boxes.append(dict(translation=(np.array(box['translation'])-axis*box['size'][2]/2).tolist(),size=box['size'],rotation=box['rotation'],velocity=velocity,name=box['detection_name'],score=box['detection_score']))
  visual[info['token']]=boxes
 (out/'detections.json').write_text(json.dumps(dict(results=visual,box_origin='Official visualization half-height adjustment in LiDAR z; raw JSON unchanged',velocity_frame='global xy',score_threshold=.25)))
 r.update(status='passed',frames=len(outputs),pipeline_seconds=wall,offline_throughput_hz=len(outputs)/wall,forward_seconds=times,peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,raw_results=str(path),annotations_used=False,metrics_not_computed='Non-keyframes have no independent official GT annotations; this run generates videos, not a new benchmark score.',settings=dict(detection_schedule_hz=4,workers=2,prefetch_factor=1,batch_size=1,input_image_size=[256,704],history_sweeps=9,precision='official FP16 wrapper'))
 save()
try:main()
except Exception:r.update(status='failed');r['failures'].append(traceback.format_exc());save();raise

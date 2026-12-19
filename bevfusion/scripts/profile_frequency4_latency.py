"""Measure detection preparation, transfer, forward and queue latency on real 4Hz sensor inputs."""
import sys,time,json,traceback,os,functools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/frequency4_latency.json'
r=dict(status='initializing',training_started=False,future_sensor_frames_used=False,failures=[])
if REPORT.exists():r['failures']=json.loads(REPORT.read_text()).get('failures',[])
def save():REPORT.write_text(json.dumps(r,indent=2));print(r['status'],r.get('completed_frames',0),flush=True)
class TimedDataset:
 def __init__(self,dataset):self.dataset=dataset
 def __len__(self):return len(self.dataset)
 def __getitem__(self,index):
  t=time.perf_counter();value=self.dataset[index]
  return value,dict(index=index,prep_started=t,prep_seconds=time.perf_counter()-t)
def timed_pack(items):
 from mmcv.parallel import collate
 payload=collate([v[0] for v in items],samples_per_gpu=1)
 return payload,items[0][1]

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
 loader=DataLoader(TimedDataset(dataset),batch_size=1,shuffle=False,num_workers=2,prefetch_factor=1,collate_fn=timed_pack)
 outputs=[];times=[];stage_times=[];torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 with torch.no_grad():
  for i,(payload,meta) in enumerate(loader):
   transfer_started=time.perf_counter();batch=scatter(payload,[0])[0];torch.cuda.synchronize();t=time.perf_counter()
   pred=model(**batch);torch.cuda.synchronize();times.append(time.perf_counter()-t);outputs.extend(pred);stage_times.append(dict(prep_seconds=meta['prep_seconds'],h2d_seconds=t-transfer_started,forward_seconds=times[-1],prep_to_result_seconds=time.perf_counter()-meta['prep_started']))
   if i%20==0 or i+1==len(dataset):r.update(status='inferencing',completed_frames=i+1);save()
 wall=time.perf_counter()-start
 r.update(status='passed',frames=len(outputs),pipeline_seconds=wall,offline_throughput_hz=len(outputs)/wall,scope='Separate timing run of same 157 inputs; no video encoding/display/network/sensor acquisition included; prefetch queue time included.',samples=stage_times,first_frame=stage_times[0],steady_state={key:dict(median_ms=float(np.median([v[key] for v in stage_times[1:]]))*1000,p95_ms=float(np.percentile([v[key] for v in stage_times[1:]],95))*1000) for key in stage_times[0]},settings=dict(batch_size=1,workers=2,prefetch_factor=1));save();return

try:main()
except Exception:r.update(status='failed');r['failures'].append(traceback.format_exc());save();raise

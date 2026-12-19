"""Run official camera+LiDAR BEVFusion on the same 81 mini validation frames."""
import os,sys,time,json,math,argparse,traceback,statistics,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUNTIME=ROOT/'runtime'
sys.path.insert(0,str(RUNTIME));os.chdir(RUNTIME)
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('CUDA_CACHE_PATH',str(ROOT/'tmp/cuda'))
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'tmp/numba'));os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/matplotlib'))
for d in ['cuda','numba','matplotlib']:(ROOT/'tmp'/d).mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);args=p.parse_args()
name='smoke' if args.limit else 'mini_val_001';OUT=ROOT/'results'/name;OUT.mkdir(parents=True,exist_ok=True)
REPORT=ROOT/'reports'/('inference_'+name+'.json')
r=dict(status='initializing',training_started=False,source_commit='db75150717a9462cb60241e36ba28d65f6908607',scope='Camera+LiDAR pretrained system on mini_val; not a controlled modality ablation or full nuScenes benchmark',failures=[])
if REPORT.exists():
    previous=json.loads(REPORT.read_text());r['failures']=previous.get('failures',[]);r['launch_attempt']=previous.get('launch_attempt',1)+1
def save():
    r['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());REPORT.write_text(json.dumps(r,indent=2,allow_nan=False))
try:
    import numpy as np,torch,mmcv
    from mmcv.parallel import collate,scatter
    from mmcv.runner import load_checkpoint,wrap_fp16_model
    from torchpack.utils.config import configs
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from mmdet3d.utils import recursive_eval
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    import random;random.seed(0)
    data=ROOT/'data/nuscenes';info=data/'nuscenes_infos_val.pkl'
    pre=json.loads((ROOT/'reports/preflight.json').read_text())
    if not info.exists():
        r['status']='generate_official_infos';save()
        from nuscenes.nuscenes import NuScenes
        from tools.data_converter.nuscenes_converter import _fill_trainval_infos
        nusc=NuScenes(version='v1.0-mini',dataroot=str(data),verbose=False)
        tokens=set(pre['selected_sample_tokens']);selected=[s for s in nusc.sample if s['token'] in tokens]
        class SelectedScenes:
            def __init__(self,base,samples):self.base=base;self.sample=samples
            def __getattr__(self,key):return getattr(self.base,key)
        val_scenes={s['scene_token'] for s in selected}
        train_infos,val_infos=_fill_trainval_infos(SelectedScenes(nusc,selected),set(),val_scenes,test=False,max_sweeps=9)
        assert not train_infos and len(val_infos)==81
        mmcv.dump(dict(infos=val_infos,metadata=dict(version='v1.0-mini')),str(info))
    cfgpath=RUNTIME/'configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml'
    configs.load(str(cfgpath),recursive=True);cfg=mmcv.Config(recursive_eval(configs),filename=str(cfgpath))
    cfg.data.samples_per_gpu=1;cfg.data.workers_per_gpu=0
    ds_cfg=cfg.data.test
    ds_cfg.dataset_root=str(data);ds_cfg.ann_file=str(info);ds_cfg.test_mode=True
    pipeline=[]
    for transform in ds_cfg.pipeline:
        if transform['type'] in ['LoadAnnotations3D','LoadBEVSegmentation']:continue
        if transform['type']=='Collect3D':transform['keys']=[k for k in transform['keys'] if not k.startswith('gt_')]
        pipeline.append(transform)
    ds_cfg.pipeline=pipeline
    cfg.model.encoders.camera.backbone.init_cfg=None
    cfg.dump(str(OUT/'config.yaml'))
    dataset=build_dataset(ds_cfg)
    assert len(dataset)==81
    assert {i['token'] for i in dataset.data_infos}==set(pre['selected_sample_tokens'])
    r.update(status='loading_model',frames=len(dataset),settings=dict(batch_size=1,workers=0,precision='official FP16 wrapper',image_size=list(cfg.image_size),voxel_size=list(cfg.voxel_size),sweeps=9,point_cloud_range=list(cfg.point_cloud_range),pipeline_changes='Skip ground-truth annotation/map loading for detection inference; ground truth is used only by the evaluator'))
    save()
    model=build_model(cfg.model)
    if cfg.get('fp16') is not None:wrap_fp16_model(model)
    checkpoint=load_checkpoint(model,str(ROOT/'models/bevfusion-det.pth'),map_location='cpu',strict=True)
    r['checkpoint_strict_load']=True;r['checkpoint_meta']={k:checkpoint.get('meta',{}).get(k) for k in ['epoch','iter','mmdet_version']}
    del checkpoint
    model.CLASSES=dataset.CLASSES;model.cuda().eval()
    torch.backends.cudnn.benchmark=False
    outputs=[];times=[];e2e=[];torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    total=min(args.limit,len(dataset)) if args.limit else len(dataset)
    for i in range(total):
        t0=time.perf_counter();batch=scatter(collate([dataset[i]],samples_per_gpu=1),[0])[0]
        torch.cuda.synchronize();t1=time.perf_counter()
        with torch.no_grad():prediction=model(**batch)
        torch.cuda.synchronize();elapsed=time.perf_counter()-t1;times.append(elapsed);e2e.append(time.perf_counter()-t0);outputs.extend(prediction)
        r.update(status='inferencing',completed_frames=i+1,forward_seconds_last=elapsed,peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
        if i==0:r['first_frame']=dict(token=dataset.data_infos[i]['token'],boxes=len(prediction[0]['scores_3d']),boxes_above_025=int((prediction[0]['scores_3d']>=.25).sum()))
        if (i+1)%10==0 or i==0 or i+1==total:save();print('INFERENCE',i+1,'/',total,'forward_seconds',round(elapsed,3),flush=True)
    r['inference_wall_seconds']=time.perf_counter()-started
    r['timing']=dict(first_forward_seconds=times[0],median_forward_after_first_seconds=statistics.median(times[1:]) if len(times)>1 else None,median_e2e_after_first_seconds=statistics.median(e2e[1:]) if len(e2e)>1 else None,forward_seconds=times,e2e_seconds=e2e,scope='Single-process forward includes model postprocessing and result CPU transfers; e2e also includes loading, preprocessing and H2D. First forward reported separately. Not a matched BEVFormer latency benchmark.')
    if not args.limit:
        mmcv.dump(outputs,str(OUT/'predictions.pkl'))
        r['status']='evaluating';save();t0=time.perf_counter()
        metrics=dataset.evaluate(outputs,metric='bbox',jsonfile_prefix=str(OUT/'evaluation'))
        r['evaluation_seconds']=time.perf_counter()-t0
        r['metrics']={k:float(v) if math.isfinite(float(v)) else None for k,v in metrics.items()}
        r['NDS']=float(metrics['object/nds']);r['mAP']=float(metrics['object/map'])
    r['status']='passed';save();print('FUSION INFERENCE PASSED',json.dumps({k:r[k] for k in ['frames','NDS','mAP','peak_gpu_allocated_mib'] if k in r}),flush=True)
except Exception:
    r['status']='failed';r['failures'].append(traceback.format_exc());save();traceback.print_exc();sys.exit(1)

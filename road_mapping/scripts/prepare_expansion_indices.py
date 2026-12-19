"""CPU-only map annotation/index preparation for the expanded V2 experiment."""
from pathlib import Path
import json,os,pickle,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];PLAN=ROOT/'data/nuscenes_expansion';DATA=ROOT/'data/nuscenes_expanded'
sys.path[:0]=[str(ROOT/'runtime'),str(ROOT.parent/'bevformer/vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(ROOT/'runtime')
STATE=dict(status='initializing',training_started=False,gpu_used=False)
def report():(ROOT/'reports/nuscenes_expansion_indices.json').write_text(json.dumps(STATE,indent=2)+'\n')
def main():
    report()
    for limit_path in [Path('/sys/fs/cgroup/memory/memory.limit_in_bytes'),Path('/sys/fs/cgroup/memory.max')]:
        if limit_path.is_file():
            value=limit_path.read_text().strip()
            if value.isdigit() and int(value)<2_000_000_000:
                raise RuntimeError('Legacy map preparation needs at least 2 GB container RAM; current limit is '+value+' bytes. Reuse the high-memory training environment.')
    import numpy as np,torch,mmcv
    from mmdet3d.datasets import build_dataset
    import projects.mmdet3d_plugin
    started=time.perf_counter();report()
    maps=DATA/'maps'
    if not maps.exists():maps.symlink_to(ROOT/'data/nuscenes/maps',target_is_directory=True)
    cfg=mmcv.Config.fromfile(str(ROOT/'runtime/projects/configs/maptr/maptr_tiny_r50_24e_bevformer.py'))
    classes=['divider','ped_crossing','boundary'];prepared={};counts={}
    for split in ['train','val']:
        infos=json.loads((PLAN/('infos_'+split+'.json')).read_text())
        for info in infos:
            info['can_bus']=np.array(info['can_bus'],dtype=np.float64)
            for camera in info['cams'].values():
                for field in ['sensor2lidar_rotation','sensor2lidar_translation','cam_intrinsic']:camera[field]=np.array(camera[field],dtype=np.float64)
            # Mapping does not use the object-detection labels. Empty compatibility
            # fields are not object-detection Ground Truth and must not be reused as such.
            info.update(gt_boxes=np.empty((0,7),dtype=np.float32),gt_names=np.array([],dtype=str),gt_velocity=np.empty((0,2),dtype=np.float32),num_lidar_pts=np.array([],dtype=np.int64),num_radar_pts=np.array([],dtype=np.int64),valid_flag=np.array([],dtype=bool))
        source=DATA/('mapping_online_'+split+'.pkl')
        with source.open('wb') as f:pickle.dump(dict(infos=infos,metadata=dict(version='v1.0-trainval')),f,protocol=4)
        settings=cfg.data.train.copy();settings.update(data_root=str(DATA)+'/',ann_file=str(source));settings.pop('samples_per_gpu',None)
        dataset=build_dataset(settings);count={name:0 for name in classes}
        STATE.update(status='extracting_map_labels',split=split,completed_frames=0);report()
        for i,info in enumerate(infos):
            assert dataset.data_infos[i]['token']==info['token']
            gt=dataset.vectormap_pipeline({},info)
            lines=gt['gt_bboxes_3d'].data.instance_list;labels=gt['gt_labels_3d'].data.numpy()
            info['annotation']={name:[] for name in classes}
            for line,label in zip(lines,labels):
                points=np.asarray(line.coords,dtype=np.float64);assert points.shape[1]==2 and np.isfinite(points).all()
                name=classes[int(label)];info['annotation'][name].append(points);count[name]+=1
            if (i+1)%100==0:STATE['completed_frames']=i+1;report();print('MAP_LABELS',split,i+1,'/',len(infos),flush=True)
        prepared[split]=infos;counts[split]=count
    with (ROOT/'data/nuscenes/mapping_v2_train.pkl').open('rb') as f:old=pickle.load(f)['infos']
    assert len(old)==323 and len(set(x['scene_token'] for x in old))==8
    train=sorted(old+prepared['train'],key=lambda x:x['timestamp']);val=prepared['val']
    assert not set(x['scene_token'] for x in train)&set(x['scene_token'] for x in val)
    assert len(set(x['token'] for x in train))==len(train)
    for split,infos in [('train',train),('val',val)]:
        with (DATA/('mapping_v2_'+split+'.pkl')).open('wb') as f:pickle.dump(dict(infos=infos,metadata=dict(version='v1.0-trainval')),f,protocol=4)
    STATE.update(status='completed',train_frames=len(train),validation_frames=len(val),train_scenes=len(set(x['scene_token'] for x in train)),validation_scenes=len(set(x['scene_token'] for x in val)),map_class_instances=counts,cuda_initialized=torch.cuda.is_initialized(),seconds=time.perf_counter()-started,source='Existing official map expansion, same online extraction as prior V1/V2 preparation',can_bus='New infos have pose with zero unused telemetry fields; selected LSS single-frame encoder bypasses CAN MLP. These infos are not for BEVFormer.',object_detection_labels_included=False,sensor_completeness='Must pass separate download and verification reports before training',validation_gt='Generate with the V2 dataset formatter before the new baseline evaluation')
    assert not STATE['cuda_initialized'];report();print(json.dumps(STATE),flush=True)
try:main()
except Exception as exc:STATE.update(status='failed',failure=str(exc),traceback=traceback.format_exc());report();raise

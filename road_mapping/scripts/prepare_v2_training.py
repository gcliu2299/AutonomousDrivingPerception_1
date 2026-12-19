"""Prepare V2 train annotations from existing train maps, without touching val."""
from pathlib import Path
import os,sys,pickle,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime'),str(ROOT.parent/'bevformer/vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(ROOT/'runtime')
import numpy as np,mmcv
from mmdet3d.datasets import build_dataset
import projects.mmdet3d_plugin
started=time.time();data=ROOT/'data/nuscenes'
cfg=mmcv.Config.fromfile(str(ROOT/'runtime/projects/configs/maptr/maptr_tiny_r50_24e_bevformer.py'))
cfg.data.train.update(data_root=str(data)+'/',ann_file=str(data/'mapping_train.pkl'))
cfg.data.train.pop('samples_per_gpu',None)
train=build_dataset(cfg.data.train)
with (data/'mapping_train.pkl').open('rb') as stream:payload=pickle.load(stream)
with (data/'mapping_v2_val.pkl').open('rb') as stream:val=pickle.load(stream)
assert len(payload['infos'])==len(train)
train_scenes=set(x['scene_token'] for x in payload['infos']);val_scenes=set(x['scene_token'] for x in val['infos'])
assert not train_scenes&val_scenes
samples={x['filename']:x for x in json.loads((data/'v1.0-mini/sample_data.json').read_text())}
cals={x['token']:x for x in json.loads((data/'v1.0-mini/calibrated_sensor.json').read_text())}
poses={x['token']:x for x in json.loads((data/'v1.0-mini/ego_pose.json').read_text())}
# Extract only training keyframe LiDAR from the existing archive into this module.
import tarfile
lidar_dir=ROOT/'data/training_lidar';lidar_dir.mkdir(parents=True,exist_ok=True)
needed={Path(x['lidar_path']).name for x in payload['infos']}
missing={name for name in needed if not (lidar_dir/name).is_file()}
if missing:
    print('EXTRACT_TRAIN_LIDAR',len(missing),flush=True)
    with tarfile.open(str(ROOT.parent/'bevformer/data/raw/v1.0-mini.tgz'),'r|gz') as archive:
        for member in archive:
            name=Path(member.name).name
            if name not in missing or '/LIDAR_TOP/' not in member.name:continue
            assert member.isfile()
            blob=archive.extractfile(member).read()
            assert len(blob)==member.size and len(blob)%20==0
            (lidar_dir/name).write_bytes(blob);missing.remove(name)
            if len(missing)%50==0:print('LIDAR_REMAINING',len(missing),flush=True)
            if not missing:break
    assert not missing,missing
for info in payload['infos']:info['lidar_path']=str(lidar_dir/Path(info['lidar_path']).name)

classes=['divider','ped_crossing','boundary'];counts={x:0 for x in classes}
for i,info in enumerate(payload['infos']):
    assert info['token']==train.data_infos[i]['token']
    gt=train.vectormap_pipeline({},info)
    lines=gt['gt_bboxes_3d'].data.instance_list;labels=gt['gt_labels_3d'].data.numpy()
    info['annotation']={x:[] for x in classes}
    for line,label in zip(lines,labels):
        points=np.asarray(line.coords,dtype=float)
        assert points.shape[1]==2 and np.isfinite(points).all()
        info['annotation'][classes[int(label)]].append(points)
        counts[classes[int(label)]]+=1
    for camera in info['cams'].values():
        path=Path(camera['data_path']);parts=path.parts;filename='/'.join(parts[parts.index('samples'):])
        sample=samples[filename];cal=cals[sample['calibrated_sensor_token']];pose=poses[sample['ego_pose_token']]
        camera.update(sensor2ego_rotation=cal['rotation'],sensor2ego_translation=cal['translation'],ego2global_rotation=pose['rotation'],ego2global_translation=pose['translation'])
    assert Path(info['lidar_path']).is_file(),info['lidar_path']
    if (i+1)%80==0:print('ANNOTATIONS',i+1,flush=True)
with (data/'mapping_v2_train.pkl').open('wb') as stream:pickle.dump(payload,stream)
report=dict(train_frames=len(payload['infos']),val_frames=len(val['infos']),train_scenes=len(train_scenes),val_scenes=len(val_scenes),scene_overlap=False,class_instances=counts,seconds=time.time()-started,ground_truth_source='Existing nuScenes maps; V1 online vector extraction with identical patch convention; only training scenes used',lidar_training_supervision=True)
(ROOT/'reports/v2_finetune_data.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)

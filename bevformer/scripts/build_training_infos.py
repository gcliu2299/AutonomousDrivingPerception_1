"""Build inference-only mini_val metadata from official nuScenes tables. CPU only."""
from pathlib import Path
import json
import pickle
import numpy as np
from pyquaternion import Quaternion

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/nuscenes'
def table(name):
    rows=json.loads((DATA/'v1.0-mini'/(name+'.json')).read_text())
    return {row['token']:row for row in rows}
def transform(q,t):
    m=np.eye(4);m[:3,:3]=Quaternion(q).rotation_matrix;m[:3,3]=t;return m

def main(split='mini_train'):
    scenes=table('scene');samples=table('sample');sd=table('sample_data')
    sensors=table('sensor');cal=table('calibrated_sensor');poses=table('ego_pose')
    selected=set(json.loads((ROOT/'reports/scene_splits.json').read_text())[split])
    keyframes={}
    for s in sd.values():
        if s['is_key_frame']:
            keyframes.setdefault(s['sample_token'],{})[sensors[cal[s['calibrated_sensor_token']]['sensor_token']]['channel']]=s
    camera_order=['CAM_FRONT','CAM_FRONT_RIGHT','CAM_FRONT_LEFT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
    from nuscenes.nuscenes import NuScenes
    from mmdet3d.datasets import NuScenesDataset
    nusc=NuScenes(version='v1.0-mini',dataroot=str(DATA),verbose=False)
    infos=[];errors=[]
    for scene in scenes.values():
        if scene['name'] not in selected:continue
        can_path=ROOT/'data/can_bus'/(scene['name']+'_pose.json')
        if not can_path.exists():raise FileNotFoundError('CAN pose required: '+str(can_path))
        messages=json.loads(can_path.read_text());times=np.array([m['utime'] for m in messages])
        token=scene['first_sample_token'];frame=0
        while token:
            sample=samples[token];data=keyframes[token];lidar=data['LIDAR_TOP']
            lc=cal[lidar['calibrated_sensor_token']];lp=poses[lidar['ego_pose_token']]
            global_lidar=transform(lp['rotation'],lp['translation'])@transform(lc['rotation'],lc['translation'])
            info=dict(token=token,lidar_path=str(DATA/lidar['filename']),sweeps=[],prev=sample['prev'],next=sample['next'],
                      frame_idx=frame,scene_token=scene['token'],timestamp=sample['timestamp'],
                      lidar2ego_translation=lc['translation'],lidar2ego_rotation=lc['rotation'],
                      ego2global_translation=lp['translation'],ego2global_rotation=lp['rotation'],cams={})
            msg=messages[max(0,int(np.searchsorted(times,sample['timestamp'],side='right'))-1)]
            can=list(msg['pos'])+list(msg['orientation'])
            for k in msg:
                if k not in ['utime','pos','orientation']:can.extend(msg[k])
            can.extend([0.,0.]);assert len(can)==18
            info['can_bus']=np.asarray(can,dtype=np.float64)
            for channel in camera_order:
                cam=data[channel];cc=cal[cam['calibrated_sensor_token']];cp=poses[cam['ego_pose_token']]
                global_cam=transform(cp['rotation'],cp['translation'])@transform(cc['rotation'],cc['translation'])
                lidar_cam=np.linalg.inv(global_lidar)@global_cam
                path=DATA/cam['filename']
                if not path.exists():raise FileNotFoundError(path)
                # Same column-vector sensor2lidar convention as official obtain_sensor2top.
                info['cams'][channel]=dict(data_path=str(path),type=channel,sample_data_token=cam['token'],
                    sensor2ego_translation=cc['translation'],sensor2ego_rotation=cc['rotation'],
                    ego2global_translation=cp['translation'],ego2global_rotation=cp['rotation'],timestamp=cam['timestamp'],
                    sensor2lidar_rotation=lidar_cam[:3,:3],sensor2lidar_translation=lidar_cam[:3,3],
                    cam_intrinsic=np.asarray(cc['camera_intrinsic'],dtype=np.float64))
                test=np.array([1.,2.,5.,1.]);recovered=np.linalg.inv(lidar_cam)@(lidar_cam@test)
                errors.append(float(np.max(np.abs(recovered-test))))
            indexed=nusc.get('sample',token)
            _,boxes,_=nusc.get_sample_data(lidar['token'])
            anns=[nusc.get('sample_annotation',t) for t in indexed['anns']]
            assert len(boxes)==len(anns)
            locs=np.asarray([b.center for b in boxes]).reshape(-1,3)
            dims=np.asarray([b.wlh for b in boxes]).reshape(-1,3)
            rots=np.asarray([b.orientation.yaw_pitch_roll[0] for b in boxes]).reshape(-1,1)
            velo=np.asarray([nusc.box_velocity(t)[:2] for t in indexed['anns']]).reshape(-1,2)
            for i in range(len(boxes)):
                v=np.array([velo[i,0],velo[i,1],0.])
                v=v @ np.linalg.inv(Quaternion(lp['rotation']).rotation_matrix).T @ np.linalg.inv(Quaternion(lc['rotation']).rotation_matrix).T
                velo[i]=v[:2]
            info.update(gt_boxes=np.concatenate([locs,dims,-rots-np.pi/2],axis=1),
                gt_names=np.asarray([NuScenesDataset.NameMapping.get(b.name,b.name) for b in boxes]),
                gt_velocity=velo,num_lidar_pts=np.asarray([a['num_lidar_pts'] for a in anns]),
                num_radar_pts=np.asarray([a['num_radar_pts'] for a in anns]),
                valid_flag=np.asarray([(a['num_lidar_pts']+a['num_radar_pts'])>0 for a in anns],dtype=bool))
            infos.append(info);token=sample['next'];frame+=1
        assert frame==scene['nbr_samples']
    infos.sort(key=lambda s:s['timestamp'])
    target=DATA/('nuscenes_infos_temporal_'+('train' if split=='mini_train' else 'val_labeled')+'.pkl')
    with target.open('wb') as f:pickle.dump(dict(infos=infos,metadata=dict(version='v1.0-mini')),f,protocol=4)
    report=dict(samples=len(infos),scenes=sorted(selected),camera_images=len(infos)*6,
                max_transform_roundtrip_error=max(errors),uses_lidar_measurements=False,
                uses_camera_calibration_and_ego_motion=True,scope='camera-only training/evaluation with official 3D annotations')
    (ROOT/('reports/infos_'+split+'_labeled.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    main('mini_train')
    main('mini_val')

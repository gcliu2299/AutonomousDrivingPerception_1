"""Prepare camera-only mini training data. Reuse official-format converter logic."""
from pathlib import Path
import json, tarfile, shutil, subprocess, zipfile
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/nuscenes'
def remaining():
    used=int(subprocess.check_output(['du','-sb','/workspace']).split()[0])
    return 40_000_000_000-used
def table(name):
    return json.loads((DATA/'v1.0-mini'/(name+'.json')).read_text())
def images():
    split=json.loads((ROOT/'reports/scene_splits.json').read_text())
    names=set(split['mini_train'])
    scenes={s['token'] for s in table('scene') if s['name'] in names}
    samples={s['token'] for s in table('sample') if s['scene_token'] in scenes}
    sensors={s['token']:s['modality'] for s in table('sensor')}
    calibrated={s['token']:sensors[s['sensor_token']] for s in table('calibrated_sensor')}
    wanted={s['filename'] for s in table('sample_data') if s['is_key_frame'] and s['sample_token'] in samples and calibrated[s['calibrated_sensor_token']]=='camera'}
    missing={n for n in wanted if not (DATA/n).exists()}
    archive=ROOT/'data/raw/v1.0-mini.tgz'
    peak=0
    with tarfile.open(archive,'r|gz') as tar:
        for m in tar:
            if m.name.lstrip('./') in missing: peak+=m.size
    available=remaining()
    print('SPACE before extraction GB',available/1e9,'new camera GB',peak/1e9,flush=True)
    # Reserve persistent checkpoints plus an atomic replacement checkpoint.
    if available-peak-4_600_000_000 < 5_000_000_000:
        raise RuntimeError('Insufficient space for extraction plus checkpoint peak and 5GB floor')
    count=0
    with tarfile.open(archive,'r|gz') as tar:
        for m in tar:
            n=m.name[2:] if m.name.startswith('./') else m.name
            if n not in missing or not m.isfile():continue
            dest=(DATA/n).resolve()
            assert DATA.resolve() in dest.parents
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(m) as src,dest.open('wb') as out:shutil.copyfileobj(src,out)
            count+=1
            if count%300==0:print('EXTRACTED',count,'/',len(missing),flush=True)
    assert all((DATA/n).exists() for n in wanted)
    report=dict(training_scenes=sorted(names),training_samples=len(samples),camera_images=len(wanted),new_image_bytes=peak,remaining_bytes=remaining(),lidar_measurements_used=False)
    (ROOT/'reports/training_data.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
    return split
def can_pose(split):
    import hashlib
    root=ROOT/'data/can_bus';root.mkdir(exist_ok=True)
    names=split['mini_train']+split['mini_val']
    if all((root/(n+'_pose.json')).exists() for n in names):return
    url='https://huggingface.co/datasets/Kevinwjw/Uniscene_mini_dataset/resolve/bbcd7fe7f75cc86c973f5a2adb308e815ba74b9b/can_bus.zip'
    archive=Path('/tmp/a2_can_bus.zip')
    if not archive.exists():
        if shutil.disk_usage('/tmp').free < 2_000_000_000:raise RuntimeError('Temporary CAN download needs 2GB free')
        subprocess.run(['curl','-fL','--retry','1','--max-time','180',url,'-o',str(archive)],check=True)
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    assert h.hexdigest()=='3c68b94c001e8bd05a19886ecb2c6854e0cd69d7005ed9a94d13d45d2951e83f'
    records=[]
    with zipfile.ZipFile(archive) as z:
        for scene in names:
            member=next(n for n in z.namelist() if n.endswith('/'+scene+'_pose.json') or n==scene+'_pose.json')
            data=z.read(member);json.loads(data);dest=root/(scene+'_pose.json')
            if dest.exists():assert dest.read_bytes()==data,scene
            else:dest.write_bytes(data)
            records.append(dict(scene=scene,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    (ROOT/'reports/training_can_bus.json').write_text(json.dumps(dict(source=url,archive_sha256=h.hexdigest(),files=records,existing_validation_pose_files_match=True),indent=2))

def converter():
    # Keep the previously validated camera/ego transform construction.
    src=(ROOT/'scripts/build_infos.py').read_text()
    src=src.replace('def main():',"def main(split='mini_train'):")
    src=src.replace("['mini_val'])","[split])")
    src=src.replace("    infos=[];errors=[]","    from nuscenes.nuscenes import NuScenes\n    from mmdet3d.datasets import NuScenesDataset\n    nusc=NuScenes(version='v1.0-mini',dataroot=str(DATA),verbose=False)\n    infos=[];errors=[]")
    marker="            infos.append(info);token=sample['next'];frame+=1"
    assert marker in src
    insert="""            indexed=nusc.get('sample',token)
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
"""
    src=src.replace(marker,insert+marker)
    src=src.replace("DATA/'nuscenes_infos_temporal_val.pkl'","DATA/('nuscenes_infos_temporal_'+('train' if split=='mini_train' else 'val_labeled')+'.pkl')")
    src=src.replace("ROOT/'reports/infos.json'","ROOT/('reports/infos_'+split+'_labeled.json')")
    src=src.replace("scope='inference metadata only; not training annotations'","scope='camera-only training/evaluation with official 3D annotations'")
    src=src.replace("if __name__=='__main__':main()","if __name__=='__main__':\n    main('mini_train')\n    main('mini_val')")
    (ROOT/'scripts/build_training_infos.py').write_text(src)
if __name__=='__main__':
    split=images();can_pose(split);converter()
    print('CAMERA DATA READY; RUN build_training_infos.py USING PROJECT VENV',flush=True)

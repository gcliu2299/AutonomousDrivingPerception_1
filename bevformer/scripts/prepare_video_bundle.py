"""Package two validation scenes for local video rendering; standard library only."""
from pathlib import Path
import json,zipfile,hashlib,subprocess,gc
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/nuscenes'
NAMES=['scene-0103','scene-0916']
ORDER=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
MAPPING={'movable_object.barrier':'barrier','vehicle.bicycle':'bicycle','vehicle.bus.bendy':'bus','vehicle.bus.rigid':'bus',
'vehicle.car':'car','vehicle.construction':'construction_vehicle','vehicle.motorcycle':'motorcycle',
'human.pedestrian.adult':'pedestrian','human.pedestrian.child':'pedestrian','human.pedestrian.construction_worker':'pedestrian',
'human.pedestrian.police_officer':'pedestrian','movable_object.trafficcone':'traffic_cone','vehicle.trailer':'trailer','vehicle.truck':'truck'}
def table(name):
    with (DATA/'v1.0-mini'/(name+'.json')).open() as f:return json.load(f)
def remaining():
    return 40_000_000_000-int(subprocess.check_output(['du','-sb','/workspace']).split()[0])
def main():
    scenes={r['name']:r for r in table('scene') if r['name'] in NAMES}
    samples={r['token']:r for r in table('sample')}
    tokens=set()
    for scene in scenes.values():
        token=scene['first_sample_token']
        while token:tokens.add(token);token=samples[token]['next']
    sensors={r['token']:r['channel'] for r in table('sensor')}
    calibrations={r['token']:r for r in table('calibrated_sensor')}
    selected={}
    for r in table('sample_data'):
        if r['is_key_frame'] and r['sample_token'] in tokens:
            channel=sensors[calibrations[r['calibrated_sensor_token']]['sensor_token']]
            if channel in ORDER+['LIDAR_TOP']:selected.setdefault(r['sample_token'],{})[channel]=r
    needed_poses={r['ego_pose_token'] for channels in selected.values() for r in channels.values()}
    poses={r['token']:r for r in table('ego_pose') if r['token'] in needed_poses}
    categories={r['token']:r['name'] for r in table('category')}
    instance_names={r['token']:MAPPING.get(categories[r['category_token']]) for r in table('instance')}
    gt={}
    for r in table('sample_annotation'):
        if r['sample_token'] in tokens and instance_names[r['instance_token']]:
            gt.setdefault(r['sample_token'],[]).append(dict(translation=r['translation'],size=r['size'],rotation=r['rotation'],
                name=instance_names[r['instance_token']]))
    gc.collect()
    run=json.loads((ROOT/'reports/training_run_001.json').read_text())
    epoch=run['best_epoch']
    files=list((ROOT/('results/mini_finetune_001/validation_%02d'%epoch)).rglob('results_nusc.json'))
    assert len(files)==1
    with files[0].open() as f:full_predictions=json.load(f)['results']
    predictions={}
    for token in tokens:
        predictions[token]=[dict(translation=r['translation'],size=r['size'],rotation=r['rotation'],
            name=r['detection_name'],score=r['detection_score']) for r in full_predictions[token] if r['detection_score']>=.25]
    del full_predictions;gc.collect()
    manifest=dict(run=1,epoch=epoch,score_threshold=.25,keyframe_rate_hz=2,camera_order=ORDER,scenes=[],
        source_predictions=str(files[0].relative_to(ROOT)),coordinate_frame='global; camera_to_ego and ego_to_global calibration provided')
    entries=[]
    for name in NAMES:
        scene=scenes[name];frames=[];token=scene['first_sample_token'];index=0
        while token:
            sample=samples[token];channels=selected[token];lidar=channels['LIDAR_TOP'];ep=poses[lidar['ego_pose_token']]
            frame=dict(token=token,index=index,timestamp=sample['timestamp'],ego_pose=dict(translation=ep['translation'],rotation=ep['rotation']),
                ground_truth=gt.get(token,[]),predictions=predictions[token],cameras={})
            for channel in ORDER:
                r=channels[channel];cal=calibrations[r['calibrated_sensor_token']];pose=poses[r['ego_pose_token']]
                source=DATA/r['filename'];assert source.exists(),source
                arc='images/%s/%s/%03d.jpg'%(name,channel,index)
                frame['cameras'][channel]=dict(image=arc,intrinsic=cal['camera_intrinsic'],
                    sensor_translation=cal['translation'],sensor_rotation=cal['rotation'],
                    ego_translation=pose['translation'],ego_rotation=pose['rotation'],timestamp=r['timestamp'])
                entries.append((source,arc))
            frames.append(frame);token=sample['next'];index+=1
        assert len(frames)==scene['nbr_samples']
        manifest['scenes'].append(dict(name=name,description=scene['description'],frames=frames))
    image_bytes=sum(source.stat().st_size for source,arc in entries)
    left=remaining();print('NETWORK REMAINING GB',left/1e9,'IMAGE BYTES',image_bytes,flush=True)
    if left-image_bytes-10_000_000<5_000_000_000:raise RuntimeError('Bundle would cross 5GB storage floor')
    target=ROOT/'cache/video_val_bundle.zip';target.parent.mkdir(exist_ok=True)
    pending=target.with_suffix('.zip.part')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_STORED) as z:
        z.writestr('manifest.json',json.dumps(manifest),compress_type=zipfile.ZIP_DEFLATED)
        for source,arc in entries:z.write(source,arc)
    pending.replace(target)
    digest=hashlib.sha256()
    with target.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):digest.update(block)
    report=dict(bundle=str(target.relative_to(ROOT)),bytes=target.stat().st_size,sha256=digest.hexdigest(),
        scenes={r['name']:len(r['frames']) for r in manifest['scenes']},camera_images=len(entries),
        image_bytes=image_bytes,network_remaining_bytes=remaining(),gpu_used=False,training_started=False)
    (ROOT/'reports/video_bundle.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()

"""Validate expanded MapTRv2 labels/pipelines and format validation Ground Truth."""
from pathlib import Path
import csv,hashlib,json,os,pickle,sys,time,traceback,zipfile
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/nuscenes_expanded';OUT=ROOT/'results/nuscenes_expansion_labels';OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(ROOT/'runtime_v2'),str(ROOT/'cache/v2_pool_build'),str(ROOT/'cache/v2_legacy_pool_build'),str(ROOT.parent/'bevformer/vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(ROOT/'runtime_v2');os.environ.setdefault('OMP_NUM_THREADS','4')
STATE=dict(status='initializing',training_started=False,model_built=False,gpu_compute_used=False)
def report():(ROOT/'reports/nuscenes_expansion_label_checks.json').write_text(json.dumps(STATE,indent=2)+'\n')
def main():
    report();started=time.perf_counter()
    import numpy as np,torch,mmcv
    torch.set_num_threads(4)
    from mmdet3d.datasets import build_dataset
    from mmcv.parallel import DataContainer,collate
    import projects.mmdet3d_plugin
    completed=json.loads((ROOT/'reports/nuscenes_expansion_indices.json').read_text());assert completed['status']=='completed'
    verified=json.loads((ROOT/'reports/nuscenes_expansion_verification.json').read_text());assert verified['status']=='passed'
    cfg=mmcv.Config.fromfile(str(ROOT/'runtime_v2/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py'))
    assert cfg.model.pts_bbox_head.transformer.encoder.type=='LSSTransform'
    assert cfg.queue_length==1
    for split in ['train','val']:
        cfg.data[split].update(data_root=str(DATA)+'/',ann_file=str(DATA/('mapping_v2_'+split+'.pkl')))
        cfg.data[split].pop('samples_per_gpu',None)
    cfg.data.val.update(map_ann_file=str(DATA/'map_gt_val.json'),test_mode=True)
    cfg.dump(str(OUT/'data_config.py'))
    train=build_dataset(cfg.data.train);val=build_dataset(cfg.data.val)
    assert len(train)==1199 and len(val)==200
    train_tokens={x['token'] for x in train.data_infos};val_tokens={x['token'] for x in val.data_infos}
    assert not train_tokens&val_tokens
    assert not {x['scene_token'] for x in train.data_infos}&{x['scene_token'] for x in val.data_infos}
    classes=['divider','ped_crossing','boundary'];counts={};empty={};paths=set();max_bounds=0.
    for name,dataset in [('train',train),('val',val)]:
        counts[name]={key:0 for key in classes};empty[name]=0
        for info in dataset.data_infos:
            paths.add(info['lidar_path']);paths.update(x['data_path'] for x in info['cams'].values())
            assert set(info['annotation'])==set(classes)
            instances=0
            for key,lines in info['annotation'].items():
                for line in lines:
                    xy=np.asarray(line);assert xy.ndim==2 and xy.shape[0]>=2 and xy.shape[1]==2 and np.isfinite(xy).all()
                    assert np.max(np.abs(xy[:,0]))<=15.01 and np.max(np.abs(xy[:,1]))<=30.01
                    instances+=1;counts[name][key]+=1
            empty[name]+=int(instances==0)
    missing=[path for path in paths if not Path(path).is_file()];assert not missing,missing[:3]
    STATE.update(status='formatting_validation_gt',map_instances=counts,empty_map_frames=empty,referenced_sensor_files=len(paths),missing_sensor_paths=0);report()
    val._format_gt()
    gt=json.loads((DATA/'map_gt_val.json').read_text());assert {x['sample_token'] for x in gt['GTs']}==val_tokens
    # Test actual V2 CPU input pipelines, including LiDAR-derived depth and aux masks.
    selected=[0,len(train)//2,len(train)-1];batches=[]
    for index in selected:
        example=train[index]
        required={'img','img_metas','gt_bboxes_3d','gt_labels_3d','gt_depth','gt_seg_mask','gt_pv_seg_mask'}
        assert required.issubset(example),set(example)
        record=dict(index=index)
        for key in ['img','gt_labels_3d','gt_depth','gt_seg_mask','gt_pv_seg_mask']:
            field=example[key];value=field.data if isinstance(field,DataContainer) else field
            assert isinstance(value,(torch.Tensor,np.ndarray)),(key,type(value))
            assert bool(torch.isfinite(value).all()) if torch.is_tensor(value) else bool(np.isfinite(value).all()),key
            record[key+'_shape']=list(value.shape)
        labels=example['gt_labels_3d'].data
        assert labels.numel()>0 and int(labels.min())>=0 and int(labels.max())<=2
        field=example['gt_depth'];depth=field.data if isinstance(field,DataContainer) else field
        assert (depth>0).any()
        batch=collate([example],samples_per_gpu=1)
        assert torch.is_tensor(batch['gt_depth']) and torch.isfinite(batch['gt_depth']).all()
        record['collated_depth_shape']=list(batch['gt_depth'].shape)
        record['nonzero_depth_pixels']=int((depth>0).sum());batches.append(record)
    first=val[0];assert set(first).issubset({'img','img_metas'})
    STATE['cpu_pipeline_samples']=batches;STATE['validation_input_keys']=sorted(first)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#4788d5','#dc963d','#5fa679'];indices=[0,len(val)//2,len(val)-1]
    for i in indices:
        row=val.data_infos[i];fig,ax=plt.subplots(figsize=(5,7))
        for key,color in zip(classes,colors):
            for line in row['annotation'][key]:
                xy=np.asarray(line);ax.plot(xy[:,0],xy[:,1],color=color,linewidth=2)
        ax.set(xlim=(-15,15),ylim=(-30,30),xlabel='Reference X (m)',ylabel='Reference Y (m)',title='Validation map labels | frame '+str(i));ax.set_aspect('equal');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(str(OUT/('map_labels_f%03d.png'%i)),dpi=120);plt.close(fig)
    records={}
    for path in [DATA/'mapping_v2_train.pkl',DATA/'mapping_v2_val.pkl',DATA/'map_gt_val.json']:
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
        records[path.name]=dict(bytes=path.stat().st_size,sha256=h.hexdigest())
    STATE.update(status='completed',train_frames=len(train),validation_frames=len(val),train_scenes=len({x['scene_token'] for x in train.data_infos}),validation_scenes=len({x['scene_token'] for x in val.data_infos}),validation_gt_frames=len(gt['GTs']),cuda_initialized=torch.cuda.is_initialized(),artifacts=records,seconds=time.perf_counter()-started,scope='Labels, calibrated indices and dataset input preparation only; no neural-network model instantiated, inference or training.')
    assert not STATE['cuda_initialized'];report()
    (OUT/'README.md').write_text('Map labels and dataset input preparation only. 30 training scenes / 1199 frames; 5 validation scenes / 200 frames. Existing official map expansion labels are converted to the model reference frame. Ground Truth uses the V2 dataset formatter. Actual V2 CPU train pipelines were checked with depth and auxiliary masks; no neural network model was built or trained. Zero unused CAN telemetry placeholders are only for the selected single-frame LSS configuration, not BEVFormer.\n')
    with zipfile.ZipFile(ROOT/'results/nuscenes_expansion_labels.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in [DATA/'mapping_v2_train.pkl',DATA/'mapping_v2_val.pkl',DATA/'map_gt_val.json']:z.write(path,path.relative_to(ROOT).as_posix())
        for path in OUT.iterdir():
            if path.is_file():z.write(path,path.relative_to(ROOT).as_posix())
        for name in ['nuscenes_expansion_indices.json','nuscenes_expansion_label_checks.json']:z.write(ROOT/'reports'/name,'reports/'+name)
    print(json.dumps(STATE),flush=True)
try:main()
except Exception as exc:STATE.update(status='failed',failure=str(exc),traceback=traceback.format_exc());report();raise

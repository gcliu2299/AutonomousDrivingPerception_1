"""Matched original-scene evaluation of official and expanded-finetuned MapTRv2."""
from pathlib import Path
import copy,csv,json,os,sys,time,traceback,zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime_v2'),str(ROOT/'cache/v2_pool_build'),str(ROOT/'cache/v2_legacy_pool_build'),str(ROOT.parent/'bevformer/vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(ROOT/'runtime_v2');os.environ.setdefault('OMP_NUM_THREADS','4')
RUN=ROOT/'results/expanded_v2_original_scenes';RUN.mkdir(parents=True,exist_ok=True)
STATE=dict(status='initializing',training=False,html_modified=False,models={},independent_external_test=False)
def report():(ROOT/'reports/v2_expanded_original_scenes.json').write_text(json.dumps(STATE,indent=2,allow_nan=False)+'\n')
def main():
    report();started=time.perf_counter()
    import torch,numpy as np,mmcv
    from mmcv.parallel import collate,scatter
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    import projects.mmdet3d_plugin
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    cfg=mmcv.Config.fromfile(str(ROOT/'runtime_v2/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py'))
    cfg.model.pretrained=None;cfg.pop('fp16',None)
    cfg.data.val.update(data_root=str(ROOT/'data/nuscenes')+'/',ann_file=str(ROOT/'data/nuscenes/mapping_v2_val.pkl'),map_ann_file=str(ROOT/'results/mini_mapping_001/gt_val.json'),test_mode=True)
    cfg.data.val.pop('samples_per_gpu',None);cfg.dump(str(RUN/'config.py'))
    val=build_dataset(cfg.data.val)
    meta=json.loads((ROOT/'results/mini_mapping_001/frame_metadata.json').read_text())['frames']
    assert len(val)==81 and [x['token'] for x in val.data_infos]==[x['token'] for x in meta]
    train_infos=mmcv.load(str(ROOT/'data/nuscenes_expanded/mapping_v2_train.pkl'))['infos']
    assert not {x['scene_token'] for x in val.data_infos}&{x['scene_token'] for x in train_infos}
    gt=json.loads((ROOT/'results/mini_mapping_001/gt_val.json').read_text())
    scene_indices={name:[i for i,row in enumerate(meta) if row['scene_name']==name] for name in sorted({row['scene_name'] for row in meta})}
    assert set(scene_indices)=={'scene-0103','scene-0916'}
    STATE.update(validation_frames=len(val),scene_frames={k:len(v) for k,v in scene_indices.items()},fine_tuning_scene_overlap=False,pretraining_development_overlap=True);report()
    model=build_model(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    predictions_by_model={}
    for name,path in [('pretrained',ROOT/'models/maptrv2_nusc_r50_24ep.pth'),('expanded_epoch2',ROOT/'results/expanded_maptrv2_finetune_001/latest_model.pt')]:
        STATE.update(status='inference',current_model=name,completed_frames=0);report()
        load_checkpoint(model,str(path),map_location='cpu',strict=True);model.cuda().eval()
        predictions=[];timings=[];tick=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for i in range(len(val)):
            batch=scatter(collate([val[i]],samples_per_gpu=1),[0])[0];assert set(batch).issubset({'img','img_metas'})
            torch.cuda.synchronize();t=time.perf_counter()
            with torch.no_grad():predictions.extend(model(return_loss=False,rescale=True,**batch))
            torch.cuda.synchronize();timings.append(time.perf_counter()-t)
            if (i+1)%20==0:STATE['completed_frames']=i+1;report()
        mmcv.dump(predictions,str(RUN/(name+'_predictions.pkl')))
        STATE.update(status='evaluating',completed_frames=len(predictions));report()
        metrics=val.evaluate(predictions,metric='chamfer',jsonfile_prefix=str(RUN/(name+'_all')))
        per_scene={}
        for scene,indices in scene_indices.items():
            sub=copy.copy(val);sub.data_infos=[val.data_infos[i] for i in indices]
            tokens={row['token'] for row in sub.data_infos};subset_gt=dict(gt,GTs=[row for row in gt['GTs'] if row['sample_token'] in tokens])
            sub.map_ann_file=str(RUN/(scene+'_gt.json'));Path(sub.map_ann_file).write_text(json.dumps(subset_gt))
            assert {row['sample_token'] for row in subset_gt['GTs']}==tokens
            counts={str(k):sum(int(v['type'])==k for row in subset_gt['GTs'] for v in row['vectors']) for k in range(3)}
            m=sub.evaluate([predictions[i] for i in indices],metric='chamfer',jsonfile_prefix=str(RUN/(name+'_'+scene)))
            per_scene[scene]=dict(frames=len(indices),gt_frame_instances=counts,metrics={k:float(v) for k,v in m.items()})
        result=dict(checkpoint=str(path),checkpoint_strict_load=True,metrics={k:float(v) for k,v in metrics.items()},per_scene=per_scene,median_forward_seconds=float(np.median(timings[1:])),peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.perf_counter()-tick)
        if name=='pretrained':
            expected=json.loads((ROOT/'reports/v2_inference.json').read_text())['mapping_mAP']
            assert abs(result['metrics']['NuscMap_chamfer/mAP']-expected)<1e-4
            result['historical_baseline_reproduced']=True
        STATE['models'][name]=result;predictions_by_model[name]=predictions;report()
    keys=['mAP','divider_AP','ped_crossing_AP','boundary_AP']
    with (RUN/'metrics_comparison.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['split','model','frames']+keys)
        for split in ['all']+list(scene_indices):
            for name,row in STATE['models'].items():
                m=row['metrics'] if split=='all' else row['per_scene'][split]['metrics']
                w.writerow([split,name,len(val) if split=='all' else len(scene_indices[split])]+[m['NuscMap_chamfer/'+k] for k in keys])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    gt_by_token={row['sample_token']:row['vectors'] for row in gt['GTs']};colors=['#4788d5','#dc963d','#5fa679']
    for scene,indices in scene_indices.items():
        for i in [indices[0],indices[len(indices)//2],indices[-1]]:
            fig,axes=plt.subplots(1,3,figsize=(13,8))
            for vec in gt_by_token[meta[i]['token']]:
                xy=np.asarray(vec['pts']);axes[0].plot(xy[:,0],xy[:,1],color=colors[int(vec['type'])],linewidth=2)
            for ax,name in zip(axes[1:],['pretrained','expanded_epoch2']):
                pred=predictions_by_model[name][i]['pts_bbox']
                for xy,label,score in zip(pred['pts_3d'],pred['labels_3d'],pred['scores_3d']):
                    if float(score)<.3:continue
                    xy=np.asarray(xy);ax.plot(xy[:,0],xy[:,1],color=colors[int(label)],linewidth=2)
            for ax,title in zip(axes,['Ground Truth','Official pretrained','Expanded fine-tune epoch 2']):
                ax.set(xlim=(-15,15),ylim=(-30,30),xlabel='Reference X (m)',ylabel='Reference Y (m)',title=title);ax.set_aspect('equal');ax.grid(alpha=.2)
            fig.suptitle(scene+' | Frame '+str(i)+' | Score >= 0.30 | No temporal display filtering')
            fig.tight_layout();fig.savefig(str(RUN/(scene+'_f%03d.png'%i)),dpi=130);plt.close(fig)
    STATE.update(status='completed',total_seconds=time.perf_counter()-started);report()
    (RUN/'README.md').write_text('Original display-scene evaluation only, with no additional training. Official pretrained and expanded fine-tune epoch 2 use exactly the same 81 frame tokens, GT, preprocessing and raw prediction evaluation. Both scenes were excluded from expanded fine-tuning, but remain part of official model-development data. Per-scene AP uses upstream behavior; see GT counts when interpreting unsupported categories. No HTML predictions were replaced. Full pickle predictions remain on persistent cloud storage; vector/evaluation JSON is exported.\n')
    with zipfile.ZipFile(ROOT/'results/expanded_v2_original_scenes.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in RUN.rglob('*'):
            if path.is_file() and path.suffix not in ['.pkl','.pt','.pth']:z.write(path,path.relative_to(ROOT).as_posix())
        z.write(ROOT/'reports/v2_expanded_original_scenes.json','reports/v2_expanded_original_scenes.json')
    print('ORIGINAL SCENE EVALUATION COMPLETED',flush=True)
try:main()
except Exception as exc:STATE.update(status='failed',failure=str(exc),traceback=traceback.format_exc());report();raise

"""Official V2 pretrained inference on the exact V1 validation frames; no training."""
from pathlib import Path
import os,sys,time,json,traceback,math
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime_v2'),str(ROOT/'cache/v2_pool_build'),str(ROOT/'cache/v2_legacy_pool_build'),str(ROOT.parent/'bevformer/vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(ROOT/'runtime_v2');os.environ.setdefault('OMP_NUM_THREADS','4')
print('Loading V2 dependencies...',flush=True)
import numpy as np,torch,mmcv
from mmcv.parallel import collate,scatter
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
import projects.mmdet3d_plugin
RUN=ROOT/'results/mini_maptrv2_pretrained';RUN.mkdir(parents=True,exist_ok=True)
STATE={'status':'initializing','model':'MapTRv2 R50 24ep','training':False,'camera_only_inference':True,'source_commit':'e03f097abef19e1ba3fed5f471a8d80fbfa0a064','gt_source':'Exact V1 saved GT with matched tokens','score_threshold_for_figures':.3}
def report():(ROOT/'reports/v2_inference.json').write_text(json.dumps(STATE,indent=2,allow_nan=False))
def main():
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    cfg=mmcv.Config.fromfile(str(ROOT/'runtime_v2/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py'))
    cfg.model.pretrained=None
    cfg.data.val.update(data_root=str(ROOT/'data/nuscenes')+'/',ann_file=str(ROOT/'data/nuscenes/mapping_v2_val.pkl'),map_ann_file=str(ROOT/'results/mini_mapping_001/gt_val.json'),test_mode=True)
    cfg.data.val.pop('samples_per_gpu',None)
    cfg.dump(str(RUN/'config.py'))
    dataset=build_dataset(cfg.data.val)
    expected=json.loads((ROOT/'results/mini_mapping_001/frame_metadata.json').read_text())['frames']
    assert [r['token'] for r in dataset.data_infos]==[r['token'] for r in expected]
    STATE.update(status='loading_weights',validation_frames=len(dataset),same_frames_as_v1=True);report()
    model=build_model(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model,str(ROOT/'models/maptrv2_nusc_r50_24ep.pth'),map_location='cpu',strict=True)
    model.cuda().eval();torch.cuda.reset_peak_memory_stats()
    STATE.update(status='inference',checkpoint_strict_load=True);report()
    predictions=[];forward=[];total=[]
    for i in range(len(dataset)):
        begin=time.perf_counter();batch=scatter(collate([dataset[i]],samples_per_gpu=1),[0])[0]
        assert set(batch).issubset({'img','img_metas'}),set(batch)
        torch.cuda.synchronize();tick=time.perf_counter()
        with torch.no_grad():predictions.extend(model(return_loss=False,rescale=True,**batch))
        torch.cuda.synchronize();forward.append(time.perf_counter()-tick);total.append(time.perf_counter()-begin)
        if i==0 or (i+1)%20==0:STATE['completed_frames']=i+1;report();print('V2 INFERENCE',i+1,flush=True)
    mmcv.dump(predictions,str(RUN/'predictions.pkl'))
    STATE.update(status='evaluating',completed_frames=len(predictions),median_warm_forward_seconds=float(np.median(forward[1:])),median_frame_preprocess_and_forward_seconds=float(np.median(total[1:])),first_frame_forward_seconds=forward[0],peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20);report()
    metrics=dataset.evaluate(predictions,metric='chamfer',jsonfile_prefix=str(RUN/'evaluation'))
    STATE['metrics']={k:float(v) for k,v in metrics.items()};STATE['mapping_mAP']=STATE['metrics']['NuscMap_chamfer/mAP']
    v1=json.loads((ROOT/'reports/run001.json').read_text())['baseline']
    STATE['v1_mapping_mAP']=v1['mAP'];STATE['mapping_mAP_delta']=STATE['mapping_mAP']-v1['mAP']
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    v1pred=mmcv.load(str(ROOT/'results/mini_mapping_001/predictions_e00.pkl'))
    gt=json.loads((ROOT/'results/mini_mapping_001/gt_val.json').read_text());gt_by_token={r['sample_token']:r['vectors'] for r in gt['GTs']}
    colors=['#4788d5','#dc963d','#5fa679']
    for i in [0,20,40,60,80]:
        fig,axes=plt.subplots(1,3,figsize=(13,8))
        for vec in gt_by_token[dataset.data_infos[i]['token']]:
            pts=np.asarray(vec['pts']);axes[0].plot(pts[:,0],pts[:,1],color=colors[int(vec['type'])],linewidth=2)
        for ax,det in zip(axes[1:],[v1pred[i]['pts_bbox'],predictions[i]['pts_bbox']]):
            for pts,label,score in zip(det['pts_3d'],det['labels_3d'],det['scores_3d']):
                if float(score)<.3:continue
                pts=np.asarray(pts);ax.plot(pts[:,0],pts[:,1],color=colors[int(label)],linewidth=2)
        for ax,title in zip(axes,['Ground Truth','MapTR V1 pretrained','MapTRv2 pretrained']):
            ax.set(xlim=(-15,15),ylim=(-30,30),xlabel='Reference X (m)',ylabel='Reference Y (m)',title=title);ax.set_aspect('equal');ax.grid(alpha=.2);ax.plot(0,0,'k^')
        fig.suptitle('Frame '+str(i)+' | divider: blue | crossing: orange | boundary: green | score >= 0.30')
        fig.tight_layout();fig.savefig(str(RUN/('v1_v2_f%03d.png'%i)),dpi=130);plt.close(fig)
    import csv
    with (RUN/'v1_v2_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','mapping_mAP','divider_AP','crossing_AP','boundary_AP'])
        for name,m in [('MapTR_V1',v1['metrics']),('MapTRv2',STATE['metrics'])]:w.writerow([name]+[m['NuscMap_chamfer/'+k] for k in ['mAP','divider_AP','ped_crossing_AP','boundary_AP']])
    from projects.mmdet3d_plugin.maptr.modules import encoder
    STATE['calibration_inverse_checks']=getattr(encoder,'_calibration_inverse_checks',{})
    STATE['status']='completed';report();print('V2 RESULT',json.dumps(STATE),flush=True)
try:main()
except Exception as exc:STATE.update(status='failed',failure=str(exc),traceback=traceback.format_exc());report();raise

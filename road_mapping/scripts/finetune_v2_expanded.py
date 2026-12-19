"""Expanded nuScenes MapTRv2 fine-tune with boundary-focused checkpoint selection."""
from pathlib import Path
import argparse,copy,csv,json,math,os,random,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'runtime_v2'),str(ROOT/'cache/v2_pool_build'),str(ROOT/'cache/v2_legacy_pool_build'),str(ROOT.parent/'bevformer/vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(ROOT/'runtime_v2');os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np,torch,mmcv
from mmcv.parallel import collate,scatter
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
import projects.mmdet3d_plugin
P=argparse.ArgumentParser();P.add_argument('--epochs',type=int,default=6);P.add_argument('--lr',type=float,default=5e-6);args=P.parse_args()
RUN=ROOT/'results/expanded_maptrv2_finetune_001';RUN.mkdir(parents=True,exist_ok=True)
STATE=dict(status='initializing',training_started=False,epochs=[],pretraining_overlap_warning=True,train_scenes=30,validation_scenes=5,independent_test_set=False,source_checkpoint='Official MapTRv2 R50 24ep pretrained',html_modified=False,seed=0)

def report():(ROOT/'reports/v2_expanded_finetune001.json').write_text(json.dumps(STATE,indent=2,allow_nan=False)+'\n')
def space(reserve=2_000_000_000):
    used=int(subprocess.check_output(['du','-sB1','/workspace'],text=True).split()[0])
    left=50_000_000_000-used;STATE['estimated_quota_remaining_bytes']=left
    if left<10_000_000_000:print('SPACE WARNING',left,flush=True)
    if left-reserve<5_000_000_000:raise RuntimeError('Storage reserve would cross 5 GB safety floor')

def atomic_save(payload,path):
    pending=path.with_suffix(path.suffix+'.part');torch.save(payload,str(pending));pending.replace(path)

def main():
    space();random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0);torch.set_num_threads(4)
    cfg=mmcv.Config.fromfile(str(ROOT/'runtime_v2/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py'))
    cfg.model.pretrained=None;cfg.pop('fp16',None)
    data=ROOT/'data/nuscenes_expanded'
    cfg.data.train.update(data_root=str(data)+'/',ann_file=str(data/'mapping_v2_train.pkl'))
    cfg.data.val.update(data_root=str(data)+'/',ann_file=str(data/'mapping_v2_val.pkl'),map_ann_file=str(data/'map_gt_val.json'),test_mode=True)
    for split in ['train','val']:cfg.data[split].pop('samples_per_gpu',None)
    cfg.data.samples_per_gpu=1;cfg.data.workers_per_gpu=2
    cfg.optimizer.lr=args.lr;cfg.lr_config.warmup_iters=50;cfg.total_epochs=args.epochs
    cfg.runner=dict(type='EpochBasedRunner',max_epochs=args.epochs);cfg.work_dir=str(RUN)
    cfg.optimizer_config=dict(grad_clip=dict(max_norm=35,norm_type=2),cumulative_iters=4)
    cfg.lr_config.update(policy='CosineAnnealing',min_lr_ratio=.001,warmup='linear',warmup_ratio=1/3)
    cfg.dump(str(RUN/'config.py'))
    parameters=dict(epochs_limit=args.epochs,patience=2,batch_size=1,gradient_accumulation=4,effective_batch_size=4,optimizer='AdamW',lr=args.lr,backbone_lr=args.lr*.1,weight_decay=.01,warmup_optimizer_steps=50,warmup_start_ratio=1/3,schedule='cosine',min_lr_ratio=.001,gradient_clip=35,precision='FP32',image_scale=.5,seed=0,depth_loss=True,bev_aux_loss=True,pv_aux_loss=True,one_to_many_loss=True,selection='Boundary AP improves >=0.001 over selected best, with overall mAP no more than 0.01 below pretrained',batch_norm='Freeze running statistics, retain existing affine trainability',start='Official pretrained checkpoint, not V1 fine-tuned weights')
    STATE['parameters']=parameters;(RUN/'parameters.json').write_text(json.dumps(parameters,indent=2)+'\n')
    train=build_dataset(cfg.data.train);val=build_dataset(cfg.data.val)
    assert len(train)==1199 and len(val)==200
    assert not set(x['scene_token'] for x in train.data_infos)&set(x['scene_token'] for x in val.data_infos)
    model=build_model(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    checkpoint=load_checkpoint(model,str(ROOT/'models/maptrv2_nusc_r50_24ep.pth'),map_location='cpu',strict=True);del checkpoint
    STATE.update(checkpoint_strict_load=True,gpu=torch.cuda.get_device_name(0),train_frames=len(train),validation_frames=len(val));report()
    model.cuda();model.eval()
    def evaluate(epoch):
        model.eval();predictions=[];timings=[];started=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i in range(len(val)):
            batch=scatter(collate([val[i]],samples_per_gpu=1),[0])[0]
            assert set(batch).issubset({'img','img_metas'})
            torch.cuda.synchronize();tick=time.perf_counter()
            with torch.no_grad():predictions.extend(model(return_loss=False,rescale=True,**batch))
            torch.cuda.synchronize();timings.append(time.perf_counter()-tick)
        mmcv.dump(predictions,str(RUN/('predictions_e%02d.pkl'%epoch)))
        metrics=val.evaluate(predictions,metric='chamfer',jsonfile_prefix=str(RUN/('eval_e%02d'%epoch)))
        result=dict(epoch=epoch,mAP=float(metrics['NuscMap_chamfer/mAP']),boundary_AP=float(metrics['NuscMap_chamfer/boundary_AP']),metrics={k:float(v) for k,v in metrics.items()},validation_seconds=time.perf_counter()-started,median_forward_seconds=float(np.median(timings[1:])),peak_eval_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        (RUN/('metrics_e%02d.json'%epoch)).write_text(json.dumps(result,indent=2)+'\n')
        print('EVALUATION',json.dumps(result),flush=True);return result
    STATE['status']='baseline_evaluation';report();baseline=evaluate(0)
    STATE.update(baseline=baseline,best_epoch=0,best_mAP=baseline['mAP'],best_boundary_AP=baseline['boundary_AP']);report()
    groups=[]
    for name,p in model.named_parameters():
        if p.requires_grad:groups.append(dict(params=[p],lr=args.lr*(.1 if 'img_backbone' in name else 1.),initial_lr=args.lr*(.1 if 'img_backbone' in name else 1.)))
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    loader=torch.utils.data.DataLoader(train,batch_size=1,shuffle=True,num_workers=2,collate_fn=lambda b:collate(b,samples_per_gpu=1),pin_memory=True)
    total_steps=args.epochs*math.ceil(len(loader)/4);step=0;stale=0;whole=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        space();model.train()
        for module in model.modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
        optimizer.zero_grad(set_to_none=True)
        losses=[];components={};gradnorm=[];started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        STATE.update(status='training',training_started=True,current_epoch=epoch,completed_train_batches=0);report()
        for i,batch in enumerate(loader):
            group_start=(i//4)*4;divisor=min(4,len(loader)-group_start)
            factor=.001+.999*(1+math.cos(math.pi*step/max(1,total_steps-1)))/2
            warm=1/3+2/3*min(1,step/50)
            for group in optimizer.param_groups:group['lr']=group['initial_lr']*factor*warm
            batch=scatter(batch,[0])[0]
            outputs=model(return_loss=True,**batch);loss,logs=model._parse_losses(outputs)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            (loss/divisor).backward();losses.append(float(loss.detach().cpu()))
            for key,value in logs.items():components.setdefault(key,[]).append(float(value))
            if (i+1)%4==0 or i+1==len(loader):
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),35)
                if not torch.isfinite(norm):raise RuntimeError('Non-finite gradient norm')
                optimizer.step();optimizer.zero_grad(set_to_none=True);step+=1;gradnorm.append(float(norm))
            if i==0:
                STATE.update(first_train_loss=losses[-1],first_loss_components={k:float(v) for k,v in logs.items()},first_forward_backward_passed=True);report()
            if (i+1)%50==0:
                STATE['completed_train_batches']=i+1;STATE['last_loss_mean']=float(np.mean(losses[-50:]));report();print('TRAIN',epoch,i+1,'loss',STATE['last_loss_mean'],flush=True)
        torch.cuda.synchronize();train_seconds=time.perf_counter()-started;peak=torch.cuda.max_memory_allocated()/2**20
        STATE.update(status='validation',completed_train_batches=len(loader));report();result=evaluate(epoch)
        result.update(training_seconds=train_seconds,train_loss=float(np.mean(losses)),loss_components={k:float(np.mean(v)) for k,v in components.items()},peak_train_gpu_allocated_mib=peak,median_preclip_gradient_norm=float(np.median(gradnorm)),optimizer_steps=step,last_lr=optimizer.param_groups[-1]['lr'])
        payload=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},meta=dict(epoch=epoch,mapping_mAP=result['mAP'],boundary_AP=result['boundary_AP'],source_commit='e03f097abef19e1ba3fed5f471a8d80fbfa0a064',parameters=parameters))
        space();atomic_save(dict(payload,optimizer=optimizer.state_dict(),rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all()),RUN/'latest_model.pt')
        improved=result['boundary_AP']>=STATE['best_boundary_AP']+.001 and result['mAP']>=baseline['mAP']-.01
        if improved:
            atomic_save(payload,RUN/'best_model.pt');STATE.update(best_epoch=epoch,best_mAP=result['mAP'],best_boundary_AP=result['boundary_AP']);stale=0
        else:stale+=1
        STATE['epochs'].append(result);STATE['elapsed_training_validation_seconds']=time.perf_counter()-whole;report()
        if stale>=2:STATE['stop_reason']='Two consecutive epochs without a qualifying improvement over the selected best including pretrained';break
    STATE.update(status='completed',best_weights=str(RUN/'best_model.pt') if STATE['best_epoch'] else str(ROOT/'models/maptrv2_nusc_r50_24ep.pth'))
    report();print('FINETUNE COMPLETED',json.dumps(STATE),flush=True)
try:main()
except Exception as exc:
    STATE.update(status='failed',failure=str(exc),traceback=traceback.format_exc());report();raise

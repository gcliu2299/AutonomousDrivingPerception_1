"""Single-GPU mini fine-tuning. Official Small model/pipeline/losses; explicit loop."""
import os,sys,time,json,math,random,shutil,subprocess,traceback,functools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'runtime'
sys.path[:0]=[str(RUNTIME),str(ROOT/'vendor/mmdetection3d-f1107977dfd26155fc1f83779ee6535d2468f449')]
os.chdir(RUNTIME)
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np,torch,mmcv
from torch.utils.data import DataLoader
from mmcv.parallel import collate,scatter
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
import projects.mmdet3d_plugin
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--run-id',type=int,default=1)
parser.add_argument('--lr',type=float,default=2.5e-5)
args=parser.parse_args()
assert 1<=args.run_id<=999 and 0<args.lr<.01
LR=args.lr
RUN=ROOT/('results/mini_finetune_%03d'%args.run_id)
RUN.mkdir(parents=True,exist_ok=True)
REPORT=ROOT/('reports/training_run_%03d.json'%args.run_id)
STATUS={'status':'initializing','training_started':False,'run_dir':str(RUN),
    'source_commit':'66b65f3a1f58caf0507cb2a971b9c0e7f842376c',
    'scope':'nuScenes mini fine-tuning; pretrained-data overlap; not full validation benchmark',
    'epochs':[],'failures':[]}
if REPORT.exists():
    raise RuntimeError('Run report already exists; choose a new --run-id to preserve previous experiments')
def report():
    STATUS['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    REPORT.write_text(json.dumps(STATUS,indent=2,allow_nan=False))
def space(peak=0):
    used=int(subprocess.check_output(['du','-sb','/workspace']).split()[0])
    left=min(40_000_000_000-used,shutil.disk_usage('/workspace').free)
    if left<10_000_000_000:print('SPACE WARNING remaining GB %.3f'%(left/1e9),flush=True)
    STATUS['network_remaining_bytes']=left
    if left-peak<5_000_000_000:raise RuntimeError('Checkpoint peak would cross 5GB safety floor')
    return left
def save_checkpoint(filename,payload):
    temp=Path('/tmp')/('a2_'+filename)
    if shutil.disk_usage(temp.parent).free<6_000_000_000:
        raise RuntimeError('System temporary disk below checkpoint safety reserve')
    torch.save(payload,str(temp))
    size=temp.stat().st_size
    space(size)
    dest=RUN/filename; pending=RUN/(filename+'.part')
    shutil.copyfile(str(temp),str(pending));os.replace(str(pending),str(dest))
    temp.unlink()
    return size
def plot():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=STATUS['epochs']
    if not rows:return
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    x=[r['epoch'] for r in rows]
    axes[0].plot(x,[r['train_loss'] for r in rows],marker='o');axes[0].set_title('Train loss')
    for i,key in enumerate(['NDS','mAP'],1):
        axes[i].plot([0]+x,[STATUS['baseline'][key]]+[r[key] for r in rows],marker='o')
        axes[i].set_title('Mini validation '+key)
    for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(str(RUN/'training_curves.png'),dpi=140);plt.close(fig)
def main():
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0);torch.set_num_threads(4)
    cfg=mmcv.Config.fromfile(str(RUNTIME/'projects/configs/bevformer/bevformer_small.py'))
    data=str(ROOT/'data/nuscenes')+'/'
    cfg.data.samples_per_gpu=1;cfg.data.workers_per_gpu=2
    cfg.data.train.update(data_root=data,ann_file=data+'nuscenes_infos_temporal_train.pkl')
    for split in ['val','test']:
        cfg.data[split].update(data_root=data,ann_file=data+'nuscenes_infos_temporal_val_labeled.pkl',test_mode=True)
        cfg.data[split].pop('samples_per_gpu',None)
    cfg.optimizer.lr=LR
    cfg.load_from=str(ROOT/'models/bevformer_small_epoch_24.pth')
    cfg.work_dir=str(RUN);cfg.seed=0
    STATUS['initial_weights']=cfg.load_from
    STATUS['initialization']='official pretrained weights; new optimizer and scheduler; not resumed from run001 epoch2'
    cfg.dump(str(RUN/'config.py'))
    train=build_dataset(cfg.data.train);val=build_dataset(cfg.data.val)
    STATUS.update(status='loading_model_weights',train_samples=len(train),val_samples=len(val));report()
    model=build_model(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model,cfg.load_from,map_location='cpu',strict=True)
    model.CLASSES=train.CLASSES;model.cuda()
    groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('img_backbone.')],'lr':LR},
            {'params':[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('img_backbone.')],'lr':LR*.1}]
    optimizer=torch.optim.AdamW(groups,lr=LR,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    loader=DataLoader(train,batch_size=1,shuffle=True,num_workers=2,
        collate_fn=functools.partial(collate,samples_per_gpu=1),pin_memory=False)
    STATUS.update(status='baseline_validation',gpu=torch.cuda.get_device_name(0),train_samples=len(train),val_samples=len(val),
        hyperparameters=dict(max_epochs=24,batch_size=1,queue_length=3,image_scale=.8,precision='fp32',
            optimizer='AdamW',lr=LR,backbone_lr=LR*.1,weight_decay=.01,betas=[.9,.999],eps=1e-8,
            warmup_iters=500,warmup_ratio=1/3,cosine_by_epoch=True,min_lr_ratio=.001,grad_clip=35,
            frozen_stages=1,seed=0,workers=2,early_stop_patience=3,count_from_epoch=3,
            early_stop_nds_delta=0.,early_stop_metric='NDS'),
        total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    report()
    def evaluate(epoch):
        model.eval()
        model.prev_frame_info=dict(prev_bev=None,scene_token=None,prev_pos=0,prev_angle=0)
        predictions=[]
        started=time.time()
        with torch.no_grad():
            for i in range(len(val)):
                batch=scatter(collate([val[i]],samples_per_gpu=1),[0])[0]
                predictions.extend(model(return_loss=False,rescale=True,**batch))
                if (i+1)%20==0:
                    STATUS['validation_frame']=i+1;report();print('VALIDATION FRAME',epoch,i+1,flush=True)
        prefix=str(RUN/('validation_%02d'%epoch))
        metrics=val.evaluate(predictions,metric='bbox',jsonfile_prefix=prefix)
        result=dict(NDS=float(metrics['pts_bbox_NuScenes/NDS']),mAP=float(metrics['pts_bbox_NuScenes/mAP']),
            metrics={k:(float(v) if math.isfinite(float(v)) else None) for k,v in metrics.items()},seconds=time.time()-started)
        (RUN/('metrics_%02d.json'%epoch)).write_text(json.dumps(result,indent=2,allow_nan=False))
        print('VALIDATION',epoch,json.dumps({k:result[k] for k in ['NDS','mAP','seconds']}),flush=True)
        return result
    started=time.time()
    baseline=evaluate(0);STATUS['baseline']=baseline;STATUS['best_epoch']=0;STATUS['best_NDS']=baseline['NDS']
    STATUS['best_weights']=cfg.load_from;report()
    patience_nds=baseline['NDS'];stale=0;step=0
    history=[]
    for epoch in range(1,25):
        space(2_300_000_000)
        model.train();loss_sum=0.;epoch_start=time.time();torch.cuda.reset_peak_memory_stats()
        STATUS.update(status='training',training_started=True,current_epoch=epoch);report()
        for iteration,batch in enumerate(loader,1):
            cosine=.001+(1-.001)*(1+math.cos(math.pi*(epoch-1)/24))/2
            warm=1-(1-step/500)*(1-1/3) if step<500 else 1.
            for group,base in zip(optimizer.param_groups,[LR,LR*.1]):group['lr']=base*cosine*warm
            batch=scatter(batch,[0])[0]
            optimizer.zero_grad(set_to_none=True)
            losses=model(return_loss=True,**batch)
            loss,logs=model._parse_losses(losses)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],35)
            if not torch.isfinite(norm):raise RuntimeError('Non-finite gradients')
            optimizer.step();step+=1;loss_sum+=float(loss.detach())
            row=dict(epoch=epoch,iteration=iteration,global_step=step,loss=float(loss.detach()),grad_norm=float(norm),lr=optimizer.param_groups[0]['lr'])
            history.append(row)
            if step==1:
                STATUS['first_backward_passed']=True;STATUS['first_gradient_norm']=float(norm);report()
                print('FIRST BACKWARD AND OPTIMIZER STEP PASSED',flush=True)
            if iteration%20==0 or iteration==len(loader):
                STATUS.update(current_iteration=iteration,global_step=step,last_loss=row['loss'],peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2)
                report();print('TRAIN',json.dumps(row),flush=True)
            del batch,losses,loss
        train_seconds=time.time()-epoch_start
        peak=torch.cuda.max_memory_allocated()/1024**2
        STATUS['status']='epoch_validation';report()
        metrics=evaluate(epoch)
        result=dict(epoch=epoch,train_loss=loss_sum/len(loader),train_seconds=train_seconds,
            NDS=metrics['NDS'],mAP=metrics['mAP'],validation_seconds=metrics['seconds'],
            peak_gpu_allocated_mib=peak,global_step=step)
        STATUS['epochs'].append(result)
        if metrics['NDS']>STATUS['best_NDS']:
            save_checkpoint('best_model.pt',dict(state_dict=model.state_dict(),meta=dict(epoch=epoch,CLASSES=train.CLASSES,metrics=metrics)))
            STATUS.update(best_NDS=metrics['NDS'],best_epoch=epoch,best_weights=str(RUN/'best_model.pt'))
        save_checkpoint('latest.pt',dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
            meta=dict(epoch=epoch,global_step=step,CLASSES=train.CLASSES,config=cfg.pretty_text,metrics=metrics),
            rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all(),
            numpy_rng_state=np.random.get_state(),python_rng_state=random.getstate()))
        (RUN/'training_steps.json').write_text(json.dumps(history))
        plot()
        if epoch>=3:
            improved=metrics['NDS']>patience_nds
            stale=0 if improved else stale+1
            if improved:
                patience_nds=metrics['NDS']
        else:
            patience_nds=max(patience_nds,metrics['NDS'])
        STATUS.update(completed_epochs=epoch,stale_validation_epochs=stale,elapsed_seconds=time.time()-started)
        report();print('EPOCH COMPLETE',json.dumps(result),flush=True)
        if stale>=3:
            STATUS['stop_reason']='three validation epochs without a new best NDS after warmup';break
    STATUS.update(status='completed',elapsed_seconds=time.time()-started)
    STATUS.setdefault('stop_reason','maximum 24 epochs reached');space();report()
    print('TRAINING COMPLETED',json.dumps({k:STATUS[k] for k in ['completed_epochs','best_epoch','best_NDS','elapsed_seconds','stop_reason']}),flush=True)
try:
    main()
except Exception:
    STATUS['status']='failed';STATUS['failures'].append(traceback.format_exc());report()
    traceback.print_exc();sys.exit(1)

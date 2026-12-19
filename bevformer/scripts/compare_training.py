"""Summarize two completed mini experiments from saved reports and metrics."""
import argparse,csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--old',type=int,default=1);p.add_argument('--new',type=int,default=3)
a=p.parse_args()
def read(run):
    report=json.loads((ROOT/('reports/training_run_%03d.json'%run)).read_text())
    epoch=report['best_epoch']
    metrics=json.loads((ROOT/('results/mini_finetune_%03d/metrics_%02d.json'%(run,epoch))).read_text())
    return report,metrics
old,om=read(a.old);new,nm=read(a.new)
assert new['status']=='completed', 'Wait until the new experiment is completed'
rows=[]
for key,metric in [('NDS',None),('mAP',None),('mATE','pts_bbox_NuScenes/mATE'),('mASE','pts_bbox_NuScenes/mASE'),('mAOE','pts_bbox_NuScenes/mAOE'),('mAVE','pts_bbox_NuScenes/mAVE'),('mAAE','pts_bbox_NuScenes/mAAE')]:
    x=om[key] if metric is None else om['metrics'][metric]
    y=nm[key] if metric is None else nm['metrics'][metric]
    rows.append(dict(metric=key,old=x,new=y,delta=y-x))
out=ROOT/'reports'
with (out/'training_003_epochs.csv').open('w',newline='',encoding='utf-8') as f:
    fields=['epoch','train_loss','NDS','mAP','train_seconds','validation_seconds','peak_gpu_allocated_mib','global_step']
    w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(new['epochs'])
with (out/'training_003_comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=['metric','old','new','delta']);w.writeheader();w.writerows(rows)
classes=['car','truck','bus','trailer','construction_vehicle','pedestrian','motorcycle','bicycle','traffic_cone','barrier']
class_deltas={}
with (out/'training_003_class_ap.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['class','old_AP','new_AP','delta'])
    for c in classes:
        vals=[sum(m['metrics']['pts_bbox_NuScenes/%s_AP_dist_%s'%(c,d)] for d in ['0.5','1.0','2.0','4.0'])/4 for m in [om,nm]]
        w.writerow([c,vals[0],vals[1],vals[1]-vals[0]])
        class_deltas[c]=vals[1]-vals[0]
lines=['# Experiment003: Fine-Tuning Comparison After Lowering the Learning Rate','',
    'Official pretrained initialization for both runs; run003 does not resume run001 epoch2.',
    'Same 8 mini_train / 2 mini_val scenes, seed, architecture, input scale and training pipeline.',
    'Primary learning rate: 2.5e-5 -> 1e-5; backbone rate: 2.5e-6 -> 1e-6.',
    'Run003 uses NDS-only patience 3 after warmup; run001 was manually stopped after 5 completed epochs. Stopping policies differ.',
    'Both checkpoints selected by highest validation NDS. This is a tuning validation comparison, not an independent test or full nuScenes benchmark.','',
    '| Item | Run001 | Run003 |','|---|---:|---:|',
    '| Completed epochs | %s | %s |'%(old.get('completed_epochs',len(old['epochs'])),new['completed_epochs']),
    '| Best epoch by NDS | %s | %s |'%(old['best_epoch'],new['best_epoch']),'',
    '| Metric | Run001 best | Run003 best | Delta (new-old) |','|---|---:|---:|---:|']
lines += ['| {metric} | {old:.6f} | {new:.6f} | {delta:+.6f} |'.format(**r) for r in rows]
train=sum(e['train_seconds'] for e in new['epochs']);val=sum(e['validation_seconds'] for e in new['epochs'])+new['baseline']['seconds']
lines += ['', 'NDS/mAP: higher is better; error metrics: lower is better. mAOE is in radians.',
    'Per-class AP CSV averages the four rounded threshold APs, so small rounding differences from the official aggregate are possible.','',
    'Run003 pure training seconds: %.2f'%train,'Run003 evaluation seconds including baseline: %.2f'%val,
    'Run003 elapsed seconds: %.2f (includes evaluation, checkpoint writes and plotting; excludes imports/model initialization)'%new['elapsed_seconds'],
    'Run003 peak PyTorch allocated memory MiB: %.2f'%max(e['peak_gpu_allocated_mib'] for e in new['epochs']),
    'Stop reason: '+new['stop_reason'],
    'GPU remains running per user request; no storage expansion.',
    'Checkpoints remain on the persistent RunPod volume. Config, metrics, curves and report are synchronized to S drive.','']
best_map=max(new['epochs'],key=lambda e:e['mAP'])
lines += ['', 'Highest mAP epoch in run003: %s, mAP %.6f. The selected checkpoint still uses highest NDS.'%(best_map['epoch'],best_map['mAP']),
    'Classes with AP gains: '+', '.join(c for c,v in class_deltas.items() if v>.001),
    'Classes with AP declines: '+', '.join(c for c,v in class_deltas.items() if v<-.001),
    'Visual comparisons: results/mini_finetune_003/scene-0103_run001_vs_run003.jpg and scene-0916_run001_vs_run003.jpg. Top: run001 epoch2; bottom: run003 selected epoch. Same frames, calibration and score threshold 0.25.','']
(out/'training_003_comparison.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(dict(old_best_epoch=old['best_epoch'],new_best_epoch=new['best_epoch'],metrics=rows,train_seconds=train,evaluation_seconds=val,elapsed_seconds=new['elapsed_seconds']),indent=2))

# Reuse the exact same cached camera frames/calibration and rendering for both runs.
pred_path=ROOT/('results/mini_finetune_%03d/best_predictions.json'%a.new)
if pred_path.exists():
    import copy
    import render_dynamic as render
    from PIL import Image
    predictions=json.loads(pred_path.read_text())['results']
    manifest=json.loads((ROOT/'data/video_val/manifest.json').read_text())
    assert manifest['run']==a.old and manifest['epoch']==old['best_epoch']
    assert len(predictions)==sum(len(s['frames']) for s in manifest['scenes'])
    for scene in manifest['scenes']:
        original=scene['frames'][len(scene['frames'])//2]
        current=copy.deepcopy(original)
        current['predictions']=[dict(translation=b['translation'],size=b['size'],rotation=b['rotation'],name=b['detection_name'],score=b['detection_score']) for b in predictions[original['token']] if b['detection_score']>=.25]
        top=render.frame_image(scene,original,a.old,old['best_epoch'])
        bottom=render.frame_image(scene,current,a.new,new['best_epoch'])
        image=Image.new('RGB',(2560,1792));image.paste(top,(0,0));image.paste(bottom,(0,896))
        dest=pred_path.parent/(scene['name']+'_run001_vs_run003.jpg')
        image.save(dest,quality=94)
        print('Same-frame visual comparison:',str(dest))

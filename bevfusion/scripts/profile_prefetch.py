"""Same-frame BEVFusion CPU prefetch benchmark; no training or model changes."""
import os, sys, time, json, statistics, random, threading, subprocess, shutil, traceback, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

class TimedTransform:
    def __init__(self, transform): self.transform = transform
    def __call__(self, data):
        t = time.perf_counter()
        result = self.transform(data)
        ACTIVE_STAGES.append((type(self.transform).__name__, time.perf_counter()-t))
        return result

ACTIVE_STAGES = []
class PreparedDataset:
    def __init__(self, dataset): self.dataset = dataset
    def __len__(self): return len(self.dataset)
    def __getitem__(self, index):
        import numpy as np
        # Identical random preprocessing for each frame in every worker mode.
        random.seed(index); np.random.seed(index)
        ACTIVE_STAGES.clear()
        t = time.perf_counter()
        value = self.dataset[index]
        return value, dict(index=index, prep_started=t, prep_seconds=time.perf_counter()-t,
                           stages=list(ACTIVE_STAGES))

def pack(items):
    from mmcv.parallel import collate
    t = time.perf_counter()
    batch = collate([item[0] for item in items], samples_per_gpu=1)
    meta = items[0][1]
    meta['collate_seconds'] = time.perf_counter()-t
    meta['prepared_at'] = time.perf_counter()
    def digest(value):
        import torch, numpy as np
        from mmcv.parallel import DataContainer
        if isinstance(value, DataContainer): return digest(value.data)
        if isinstance(value, torch.Tensor): return digest(value.detach().cpu().numpy())
        if isinstance(value, np.ndarray):
            return hashlib.sha256(str((value.shape,str(value.dtype))).encode()+value.tobytes()).hexdigest()
        if isinstance(value, dict): return {k:digest(v) for k,v in value.items() if k!='metas'}
        if isinstance(value, (list,tuple)): return [digest(v) for v in value]
        return str(value)
    meta['input_digest'] = digest(batch)
    return batch, meta

def init_worker(index):
    import torch
    torch.set_num_threads(1)

def summary(values):
    import numpy as np
    return dict(mean_ms=float(np.mean(values))*1000, median_ms=float(np.median(values))*1000,
                p95_ms=float(np.percentile(values,95))*1000)

def main():
    import numpy as np, torch
    from torch.utils.data import DataLoader
    from mmcv.parallel import scatter
    reports = ROOT/'reports'; reports.mkdir(exist_ok=True)
    report = reports/'prefetch_benchmark_verified.json'
    r = dict(status='initializing', training_started=False, runs=[], failures=[],
             scope='Offline batch=1 throughput, ordered same 81 frames; not live sensor latency.',
             rng='Python and NumPy seeded by frame index identically for every mode.',
             notes=['CPU prep/queue age is not camera-to-control latency.',
                    'GPU forward includes official postprocessing and CPU result transfers.',
                    'Stage timings in workers overlap GPU work; do not add them to loop wall time.',
                    'No disk cache eviction; final serial repeat checks warm-cache/order effects.',
                    'Input tensor hashes and official metrics additionally check numerical/order differences.',
                    'Tensor hashing overhead is included equally in every mode.'])
    def save(): report.write_text(json.dumps(r,indent=2))
    save()
    try:
        # Reuse the already verified config/load path without editing the original experiment.
        source = (ROOT/'scripts/infer_mini.py').read_text()
        source = source.split('    outputs=[];times=[];e2e=[];')[0]
        source = source.replace("name='smoke' if args.limit else 'mini_val_001'", "name='profile_setup'")
        source += '\nexcept Exception:\n    raise\n'
        saved_args = sys.argv; sys.argv = [str(ROOT/'scripts/infer_mini.py')]
        env = dict(__file__=str(ROOT/'scripts/infer_mini.py'), __name__='profile_setup')
        exec(compile(source, str(ROOT/'scripts/infer_mini.py'),'exec'),env)
        sys.argv = saved_args
        dataset, model = env['dataset'],env['model']
        for i,transform in enumerate(dataset.pipeline.transforms):
            dataset.pipeline.transforms[i] = TimedTransform(transform)
        prepared = PreparedDataset(dataset)
        workspace_used = int(subprocess.check_output(['du','-sb','/workspace']).split()[0])
        free = min(40_000_000_000-workspace_used, shutil.disk_usage(ROOT).free)
        r.update(storage_free_bytes=free, gpu=torch.cuda.get_device_name(0),
                 storage_warning_below_10GB=free<10*1024**3,
                 settings=dict(batch_size=1, worker_modes=[0,2,4,0], prefetch_factor=1,
                               worker_cpu_threads=1, main_cpu_threads=4, pinned_memory=False))
        if free<5_000_000_000: raise RuntimeError('Storage below 5 GB safety floor')
        print('Storage free GiB:',round(free/1024**3,2),flush=True)
        # Warm GPU kernels outside the measured runs.
        with torch.no_grad():
            for i in range(5):
                payload,_ = pack([prepared[i]])
                model(**scatter(payload,[0])[0]); torch.cuda.synchronize()
        references = None
        reference_hashes = None
        for run_id, workers in enumerate([0,2,4,0]):
            mode = 'serial' if workers==0 else 'prefetch_%d'%workers
            options = dict(batch_size=1, shuffle=False, num_workers=workers,
                           collate_fn=pack, worker_init_fn=init_worker, pin_memory=False)
            if workers: options.update(prefetch_factor=1, persistent_workers=False)
            loader = DataLoader(prepared,**options)
            samples=[]; records=[]; outputs=[]; gpu_samples=[]; stop=threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        out=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used',
                                                     '--format=csv,noheader,nounits'],text=True,timeout=3)
                        util,mem=map(float,out.strip().splitlines()[0].split(','))
                        gpu_samples.append(dict(utilization_pct=util,memory_used_mib=mem))
                    except Exception: pass
                    stop.wait(.5)
            monitor_thread=threading.Thread(target=monitor,daemon=True);monitor_thread.start()
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
            started=time.perf_counter(); it=iter(loader); startup=time.perf_counter()-started
            with torch.no_grad():
                for i in range(len(dataset)):
                    t0=time.perf_counter(); payload,meta=next(it); t1=time.perf_counter()
                    batch=scatter(payload,[0])[0]; torch.cuda.synchronize();t2=time.perf_counter()
                    pred=model(**batch); torch.cuda.synchronize();t3=time.perf_counter()
                    outputs.extend(pred)
                    assert meta['index']==i
                    item=pred[0]
                    records.append(dict(boxes=item['boxes_3d'].tensor.detach().cpu().numpy().copy(),
                                        scores=item['scores_3d'].detach().cpu().numpy().copy(),
                                        labels=item['labels_3d'].detach().cpu().numpy().copy()))
                    meta.update(wait_seconds=t1-t0,transfer_seconds=t2-t1,forward_seconds=t3-t2,
                                consumer_step_seconds=t3-t0,prepared_to_result_seconds=t3-meta['prepared_at'],
                                prep_start_to_result_seconds=t3-meta['prep_started'])
                    samples.append(meta)
            torch.cuda.synchronize(); wall=time.perf_counter()-started
            stop.set();monitor_thread.join(timeout=4)
            del it, loader
            result=dict(mode=mode,run_id=run_id,workers=workers,frames=len(samples),wall_seconds=wall,
                        throughput_hz=len(samples)/wall,iterator_startup_seconds=startup,
                        peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
                        frame_tokens=[x['token'] for x in dataset.data_infos],samples=samples,
                        gpu_samples=gpu_samples)
            for key in ['prep_seconds','collate_seconds','wait_seconds','transfer_seconds','forward_seconds',
                        'consumer_step_seconds','prepared_to_result_seconds','prep_start_to_result_seconds']:
                result[key]=summary([x[key] for x in samples])
            stages={name for x in samples for name,_ in x['stages']}
            result['pipeline_stages']={name:summary([sum(v for n,v in x['stages'] if n==name) for x in samples])
                                       for name in sorted(stages)}
            if references is None:
                references=records;reference_hashes=[x['input_digest'] for x in samples];result['prediction_check']='reference'
            else:
                max_box=max_score=0.;same_labels=True;close=True
                for a,b in zip(references,records):
                    if any(a[k].shape!=b[k].shape for k in a):close=False;continue
                    same_labels &= bool(np.array_equal(a['labels'],b['labels']))
                    max_box=max(max_box,float(np.max(np.abs(a['boxes']-b['boxes']))))
                    max_score=max(max_score,float(np.max(np.abs(a['scores']-b['scores']))))
                    close &= bool(np.allclose(a['boxes'],b['boxes'],atol=1e-4,rtol=1e-5) and
                                  np.allclose(a['scores'],b['scores'],atol=1e-5,rtol=1e-5))
                result['prediction_check']=dict(passed=bool(close and same_labels),
                                               labels_identical=same_labels,max_box_abs_diff=max_box,
                                               max_score_abs_diff=max_score)
            result['input_tensors_identical'] = reference_hashes==[x['input_digest'] for x in samples]
            # Compare unordered retained detections as well: proposal ranking can swap numerically.
            distances=[]; score_diffs=[]; unmatched=0; kept=0
            for a,b in zip(references,records):
                aa=np.where(a['scores']>=.25)[0]; bb=set(np.where(b['scores']>=.25)[0].tolist())
                kept+=len(aa)
                for j in aa[np.argsort(-a['scores'][aa])]:
                    candidates=[k for k in bb if a['labels'][j]==b['labels'][k]]
                    if not candidates: unmatched+=1;continue
                    k=min(candidates,key=lambda k:float(np.linalg.norm(a['boxes'][j,:3]-b['boxes'][k,:3])))
                    d=float(np.linalg.norm(a['boxes'][j,:3]-b['boxes'][k,:3]))
                    if d>.5: unmatched+=1;continue
                    bb.remove(k);distances.append(d);score_diffs.append(float(abs(a['scores'][j]-b['scores'][k])))
                unmatched+=len(bb)
            result['matched_detections_at_025']=dict(reference_count=kept,unmatched_both_directions=unmatched,
                mean_center_distance_m=float(np.mean(distances)) if distances else None,
                max_center_distance_m=max(distances) if distances else None,
                max_score_difference=max(score_diffs) if score_diffs else None)
            metrics=dataset.evaluate(outputs,metric='bbox',jsonfile_prefix=str(ROOT/'tmp'/('profile_eval_%d'%run_id)))
            result['metrics']={k:float(v) for k,v in metrics.items() if k in ['object/map','object/nds']}
            r['runs'].append(result);r['status']='running';save()
            print('RUN',mode,'Hz',round(result['throughput_hz'],3),'check',result['prediction_check'],flush=True)
        r['status']='completed_exact' if all(x['prediction_check']=='reference' or x['prediction_check']['passed'] for x in r['runs']) else 'completed_with_numerical_differences'
        save(); print('BENCHMARK',r['status'],flush=True)
    except Exception:
        r['status']='failed';r['failures'].append(traceback.format_exc());save();raise

if __name__=='__main__': main()

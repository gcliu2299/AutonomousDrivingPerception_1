"""Compare saved fusion results with BEVFormer run003 selected epoch08."""
from pathlib import Path
import json,csv,math
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'bevformer'
f=json.loads((ROOT/'reports/inference_mini_val_001.json').read_text());assert f['status']=='passed' and f['completed_frames']==81
b=json.loads((BASE/'results/mini_finetune_003/metrics_08.json').read_text())
rows=[]
for name in ['NDS','mAP','mATE','mASE','mAOE','mAVE','mAAE']:
    if name in ['NDS','mAP']:x=b[name];y=f[name]
    else:x=b['metrics']['pts_bbox_NuScenes/'+name];y=f['metrics']['object/'+name]
    rows.append(dict(metric=name,bevformer=x,bevfusion=y,delta=y-x))
with (ROOT/'reports/system_comparison.csv').open('w',newline='',encoding='utf-8') as out:
    w=csv.DictWriter(out,fieldnames=['metric','bevformer','bevfusion','delta']);w.writeheader();w.writerows(rows)
classes=['car','truck','bus','trailer','construction_vehicle','pedestrian','motorcycle','bicycle','traffic_cone','barrier']
with (ROOT/'reports/class_ap_comparison.csv').open('w',newline='',encoding='utf-8') as out:
    w=csv.writer(out);w.writerow(['class','bevformer_AP','bevfusion_AP','delta'])
    for c in classes:
        x=sum(b['metrics']['pts_bbox_NuScenes/%s_AP_dist_%s'%(c,d)] for d in ['0.5','1.0','2.0','4.0'])/4
        y=sum(f['metrics']['object/%s_ap_dist_%s'%(c,d)] for d in ['0.5','1.0','2.0','4.0'])/4
        w.writerow([c,x,y,y-x])
lines=['# BEVFusion vs BEVFormer: Matched-Scene System Comparison','',
    'Comparison on the same 81 nuScenes mini_val keyframes from scene-0103 and scene-0916.',
    'BEVFormer: official pretrained initialization, fine-tuned on 8 mini_train scenes; run003 epoch 8 selected by mini_val NDS.',
    'BEVFusion: official camera + LiDAR pretrained checkpoint, with no local training or fine-tuning.',
    'Architectures and training conditions differ. This is not a controlled LiDAR ablation; no LiDAR-only run was performed. mini_val was already used for model selection and is not an independent final test.','',
    '| Metric | BEVFormer | BEVFusion | Delta (fusion - vision) |','|---|---:|---:|---:|']
lines += ['| {metric} | {bevformer:.6f} | {bevfusion:.6f} | {delta:+.6f} |'.format(**r) for r in rows]
lines += ['', 'Higher NDS/mAP and lower error metrics are better. mATE is in meters, mAOE in radians, and mAVE in meters/second. Class AP averages four rounded distance-threshold APs, so small rounding differences are possible.','',
    '## Actual Inference Settings','',
    'Batch 1, workers 0, official FP16 wrapper; images %s, voxels %s, 9 historical LiDAR sweeps.'%(f['settings']['image_size'],f['settings']['voxel_size']),
    'Peak PyTorch allocated memory: %.2f MiB; total 81-frame pipeline time including preprocessing: %.2f seconds; official evaluation: %.2f seconds.'%(f['peak_gpu_allocated_mib'],f['inference_wall_seconds'],f['evaluation_seconds']),
    'First forward: %.4f seconds; subsequent median forward: %.4f seconds; subsequent median full pipeline: %.4f seconds.'%(f['timing']['first_forward_seconds'],f['timing']['median_forward_after_first_seconds'],f['timing']['median_e2e_after_first_seconds']),
    'Forward includes postprocessing and CPU result transfers. Full pipeline also includes loading, preprocessing, and H2D. This was not a matched BEVFormer latency benchmark; no speedup claim is made.','',
    '## Files','',
    'results/mini_val_001/config.yaml: complete actual configuration.',
    'results/mini_val_001/results_nusc.json: official-format predictions.',
    'reports/inference_mini_val_001.json: timing, memory, metrics, and status.',
    'results/mini_val_001/*_fusion_camera_bev.mp4: six-camera + BEV replays.',
    'results/mini_val_001/*_bevformer_vs_fusion.jpg: matched frames, BEVFormer above BEVFusion.',
    'Videos replay 2 Hz keyframes at 2 FPS with display threshold 0.25. Official evaluation uses the full prediction set, not this display filter. Playback FPS is not real-time inference throughput.','',
    '## Environment and Compatibility','',
    'Pinned official source from 2023-02-09; the checkpoint link was public in the official 2024 README. Strict loading passed. The overlay venv references base packages in bevformer/.venv, which must be retained.',
    'Legacy CUDA cuSolver initialization failed on RTX4090. Only 3 inversions of 3 x 3 calibration matrices were moved to CPU. Numerical checks passed; architecture and weights were unchanged. See reports/compatibility.json.',
    'Legacy box origin: visualization follows official tools/visualize.py, subtracting half height in LiDAR z before global transformation. Raw results_nusc.json and official metrics are unchanged. These metrics do not fully establish vertical accuracy; downstream geometry needs a consistent box origin. See reports/box_convention.json and official issue320.',
    'Source-branch changes, missing dependencies, config-format fixes, and the initial cuSolver failure remain recorded in setup_attempt_2024.json and inference_smoke.json.','']
(ROOT/'reports/system_comparison.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(rows,indent=2))

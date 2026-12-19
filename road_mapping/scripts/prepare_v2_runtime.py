"""Isolate V2 source and metadata; leave V1 and vehicle detector environments intact."""
from pathlib import Path
import json,pickle,shutil,subprocess,zipfile
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'bevformer'
used=int(subprocess.check_output(['du','-sB1','/workspace'],text=True).split()[0])
remaining=50_000_000_000-used
print('Estimated quota remaining GB:',remaining/1e9,flush=True)
if remaining < 7_000_000_000:raise RuntimeError('Not enough headroom for V2 build above the 5 GB safety floor')
SHA='e03f097abef19e1ba3fed5f471a8d80fbfa0a064'
up=ROOT/'vendor'/('MapTR-'+SHA)
if not up.exists():
    with zipfile.ZipFile(ROOT/'cache/maptrv2-source.zip') as z:
        for n in z.namelist():
            if (ROOT/'vendor').resolve() not in (ROOT/'vendor'/n).resolve().parents:raise RuntimeError('Unsafe source archive')
        z.extractall(ROOT/'vendor')
runtime=ROOT/'runtime_v2'
if not runtime.exists():shutil.copytree(up,runtime)
patches={
 'projects/mmdet3d_plugin/__init__.py':['from .models.backbones.efficientnet import EfficientNet'],
 'projects/mmdet3d_plugin/datasets/__init__.py':['from .av2_map_dataset import CustomAV2LocalMapDataset','from .av2_offlinemap_dataset import CustomAV2OfflineLocalMapDataset'],
 'projects/mmdet3d_plugin/maptr/modules/__init__.py':['from .geometry_kernel_attention import GeometrySptialCrossAttention, GeometryKernelAttention']}
for relative,lines in patches.items():
    p=runtime/relative;s=p.read_text()
    for line in lines:
        if '# V2 optional import: '+line not in s:
            assert line in s;s=s.replace(line,'# V2 optional import: '+line)
    p.write_text(s)
p=runtime/'projects/mmdet3d_plugin/maptr/modules/encoder.py';s=p.read_text()
s=s.replace('from mmdet3d.ops import bev_pool','from road_bev_pool import bev_pool')
s=s.replace('# V2 selected LSS path uses BEVPoolv2, not legacy BEVPool.','from road_bev_pool import bev_pool')
s=s.replace('from mmdet3d.ops.bev_pool_v2.bev_pool import bev_pool_v2','from road_bev_pool_v2 import bev_pool_v2')
if 'def _inverse_calibration' not in s:
    s=s.replace('torch.inverse(', '_inverse_calibration(')
    marker='from projects.mmdet3d_plugin.bevformer.modules.encoder import BEVFormerEncoder'
    helper='''
# Calibration-only CPU inverse avoids unsupported old CUDA sparse handles on Ada GPUs.
_calibration_inverse_checks = {'checked_calls': 0, 'max_cpu_residual': 0.0}
def _inverse_calibration(tensor):
    original = tensor.cpu()
    inverse = torch.inverse(original)
    if _calibration_inverse_checks['checked_calls'] < 12:
        identity = torch.eye(original.shape[-1], dtype=original.dtype)
        residual = float((original @ inverse - identity).abs().max())
        if not torch.isfinite(inverse).all() or residual > 0.001:
            raise RuntimeError('Calibration inverse residual too large: '+str(residual))
        _calibration_inverse_checks['checked_calls'] += 1
        _calibration_inverse_checks['max_cpu_residual'] = max(_calibration_inverse_checks['max_cpu_residual'], residual)
    return inverse.to(tensor.device)
'''
    assert marker in s;s=s.replace(marker, marker+'\n'+helper)
p.write_text(s)
s=(up/'mmdetection3d/mmdet3d/ops/bev_pool_v2/bev_pool.py').read_text().replace('from . import bev_pool_v2_ext','import road_bev_pool_v2_ext as bev_pool_v2_ext')
(runtime/'road_bev_pool_v2.py').write_text(s)
s=(up/'mmdetection3d/mmdet3d/ops/bev_pool/bev_pool.py').read_text().replace('from . import bev_pool_ext','import road_bev_pool_ext as bev_pool_ext')
(runtime/'road_bev_pool.py').write_text(s)
venv=ROOT/'.venv_v2'
if not (venv/'bin/python').exists():subprocess.run([str(BASE/'.venv/bin/python'),'-m','venv',str(venv)],check=True)
def site(p):return subprocess.check_output([str(p),'-c','import sysconfig; print(sysconfig.get_paths()["purelib"])'],text=True).strip()
base_site=site(BASE/'.venv/bin/python');new_site=site(venv/'bin/python')
Path(new_site,'detector_readonly_dependencies.pth').write_text('import site; site.addsitedir('+repr(base_site)+')\n')
data=ROOT/'data/nuscenes'
with (data/'mapping_val.pkl').open('rb') as f:payload=pickle.load(f)
tables=data/'v1.0-mini'
samples={r['filename']:r for r in json.loads((tables/'sample_data.json').read_text())}
cals={r['token']:r for r in json.loads((tables/'calibrated_sensor.json').read_text())}
poses={r['token']:r for r in json.loads((tables/'ego_pose.json').read_text())}
gt=json.loads((ROOT/'results/mini_mapping_001/gt_val.json').read_text())
gt_by_token={r['sample_token']:r['vectors'] for r in gt['GTs']}
for info in payload['infos']:
    info['annotation']={k:[] for k in ['divider','ped_crossing','boundary']}
    for vec in gt_by_token[info['token']]:info['annotation'][vec['cls_name']].append(vec['pts'])
    for cam in info['cams'].values():
        path=Path(cam['data_path']);parts=path.parts;filename='/'.join(parts[parts.index('samples'):])
        sd=samples[filename];cal=cals[sd['calibrated_sensor_token']];pose=poses[sd['ego_pose_token']]
        cam.update(sensor2ego_rotation=cal['rotation'],sensor2ego_translation=cal['translation'],ego2global_rotation=pose['rotation'],ego2global_translation=pose['translation'])
with (data/'mapping_v2_val.pkl').open('wb') as f:pickle.dump(payload,f)
(ROOT/'reports/v2_runtime.json').write_text(json.dumps({'source_commit':SHA,'optional_imports_disabled':patches,'isolated_bev_pool_v2_wrapper':True,'selected_lss_uses_legacy_bev_pool':True,'calibration_inverse_compatibility':'CPU inverse for fixed camera calibration matrices only; first 12 calls checked for finite results and residual <= 0.001; learned weights unchanged','shared_dependency_site':base_site,'detector_and_v1_environments_modified':False,'validation_frames':len(payload['infos']),'ground_truth':'Exact saved V1 map GT, token-matched; not passed into the inference network.','camera_extrinsics':'Original sample_data, calibrated_sensor and ego_pose records.'},indent=2))
print('V2 metadata/runtime ready:',len(payload['infos']),flush=True)

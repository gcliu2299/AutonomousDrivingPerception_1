"""Prepare a separate BEV-only runtime; leave the pinned upstream tree intact."""
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '66b65f3a1f58caf0507cb2a971b9c0e7f842376c'
upstream = ROOT / 'vendor' / ('BEVFormer-' + COMMIT)
if not upstream.exists():
    with zipfile.ZipFile(ROOT / 'vendor/BEVFormer-source.zip') as archive:
        archive.extractall(ROOT / 'vendor')
runtime = ROOT / 'runtime'
if not runtime.exists():
    shutil.copytree(upstream, runtime)
patches = {
    'projects/mmdet3d_plugin/__init__.py': ['from .dd3d import *'],
    'projects/mmdet3d_plugin/datasets/__init__.py': [
        'from .nuscenes_dataset_v2 import CustomNuScenesDatasetV2',
        "    'CustomNuScenesDatasetV2',"],
    'projects/mmdet3d_plugin/datasets/pipelines/__init__.py': [
        'from .dd3d_mapper import DD3DMapper', "    'DD3DMapper',"],
}
for relative, lines in patches.items():
    path = runtime / relative
    content = path.read_text()
    for line in lines:
        content = content.replace(line, '# A2 BEV-only runtime: disabled unused DD3D import: ' + line)
    path.write_text(content)
config = """# Official Small architecture and image scale, mini_val only.
_base_ = ['./bevformer_small.py']
data_root = %r
info_file = data_root + 'nuscenes_infos_temporal_val.pkl'
data = dict(samples_per_gpu=1, workers_per_gpu=0,
    val=dict(data_root=data_root, ann_file=info_file, test_mode=True),
    test=dict(data_root=data_root, ann_file=info_file, test_mode=True))
load_from = None
work_dir = %r
""" % (str(ROOT / 'data/nuscenes') + '/', str(ROOT / 'results'))
(runtime / 'projects/configs/bevformer/a2_mini_val_small.py').write_text(config)
(ROOT / 'reports/runtime_patches.json').write_text(json.dumps({
    'source_commit': COMMIT, 'runtime': str(runtime),
    'disabled_imports': patches,
    'reason': 'Small BEV inference does not use DD3D or Detectron2; architecture and checkpoint keys unchanged.',
    'status': 'Runtime generated; CUDA inference has not been verified.'
}, indent=2))
print('BEV-only runtime/config generated:', runtime)

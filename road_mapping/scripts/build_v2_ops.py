"""Build only the official V2 pooling extension in a separate persistent cache."""
from pathlib import Path
import os,json,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCH_CUDA_ARCH_LIST','8.6+PTX')
os.environ.setdefault('MAX_JOBS','2')
os.environ['PATH']=str(ROOT/'.venv_v2/bin')+os.pathsep+os.environ['PATH']
if shutil.which('ninja') is None:subprocess.run([sys.executable,'-m','pip','install','ninja==1.11.1.4','--cache-dir',str(ROOT/'cache/pip')],check=True)
from torch.utils.cpp_extension import load
records=[]
for pool,name,folder in [('bev_pool_v2','road_bev_pool_v2_ext','v2_pool_build'),('bev_pool','road_bev_pool_ext','v2_legacy_pool_build')]:
    src=ROOT/'runtime_v2/mmdetection3d/mmdet3d/ops'/pool/'src'
    build=ROOT/'cache'/folder;build.mkdir(parents=True,exist_ok=True)
    load(name=name,sources=[str(src/'bev_pool.cpp'),str(src/'bev_pool_cuda.cu')],build_directory=str(build),extra_cflags=['-O2'],extra_cuda_cflags=['-O2'],verbose=True)
    records.append({'name':name,'source_pool':pool,'build_directory':str(build)})
(ROOT/'reports/v2_ops.json').write_text(json.dumps({'status':'compiled_and_imported','extensions':records,'selected_encoder_uses':'bev_pool','bev_pool_v2':'Imported by upstream but unused by this selected LSSTransform','cuda_arch':'8.6+PTX','changes_to_installed_mmdet3d':False},indent=2))
print('Both isolated pooling extensions compiled and imported.',flush=True)

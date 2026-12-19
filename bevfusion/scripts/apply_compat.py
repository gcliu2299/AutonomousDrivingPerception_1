"""Move only 3x3 calibration inverses to CPU for the legacy CUDA runtime."""
from pathlib import Path
import json,hashlib,torch
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'runtime/mmdet3d/models/vtransforms/base.py'
s=p.read_text()
helper='''
def _a2_small_matrix_inverse(matrix):
    # Legacy cu111 cuSolver cannot initialize on this GPU; only 3x3 calibration matrices.
    assert matrix.shape[-2:] == (3, 3)
    return torch.inverse(matrix.cpu()).to(device=matrix.device, dtype=matrix.dtype)

'''
if 'def _a2_small_matrix_inverse' not in s:
    assert s.count('torch.inverse(')==3
    s=s.replace('torch.inverse(','_a2_small_matrix_inverse(')
    s=s.replace('import torch\n','import torch\n'+helper,1)
    p.write_text(s)
namespace={'torch':torch};exec(helper,namespace)
a=torch.tensor([[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],[[1266.,0.,816.],[0.,1266.,491.],[0.,0.,1.]],[[.48,0.,0.],[0.,.48,0.],[0.,0.,1.]]],device='cuda')
inv=namespace['_a2_small_matrix_inverse'](a)
residual=float((a.matmul(inv)-torch.eye(3,device='cuda')).abs().max())
assert residual<1e-4,residual
r=dict(status='passed',change='Three small calibration matrix inverses use CPU LAPACK, then return to original CUDA device and dtype',matrix_shape=[3,3],identity_residual_max=residual,architecture_changed=False,weights_changed=False,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),reason='Observed CUSOLVER_STATUS_INTERNAL_ERROR at cusolverDnCreate(handle) during first fusion forward with torch1.9.1+cu111 on RTX4090',reference='https://github.com/graphdeco-inria/gaussian-splatting/issues/486')
(ROOT/'reports/compatibility.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

"""Fixed mid-scene camera/BEV comparisons using official nuScenes result JSON."""
from pathlib import Path
import json,copy
import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from nuscenes.eval.detection.utils import category_to_detection_name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
ROOT=Path(__file__).resolve().parents[1]
def main():
    report=json.loads((ROOT/'reports/training_run_001.json').read_text())
    run=Path(report['run_dir']);best=report['best_epoch']
    nusc=NuScenes(version='v1.0-mini',dataroot=str(ROOT/'data/nuscenes'),verbose=False)
    def predictions(epoch):
        files=list((run/('validation_%02d'%epoch)).rglob('results_nusc.json'))
        assert len(files)==1,files
        return json.loads(files[0].read_text())['results']
    outputs=[predictions(0),predictions(best)]
    edges=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for name in ['scene-0103','scene-0916']:
        scene=next(s for s in nusc.scene if s['name']==name)
        token=scene['first_sample_token'];samples=[]
        while token:
            sample=nusc.get('sample',token);samples.append(sample);token=sample['next']
        sample=samples[len(samples)//2];token=sample['token']
        cam=nusc.get('sample_data',sample['data']['CAM_FRONT'])
        cc=nusc.get('calibrated_sensor',cam['calibrated_sensor_token'])
        cp=nusc.get('ego_pose',cam['ego_pose_token'])
        lidar=nusc.get('sample_data',sample['data']['LIDAR_TOP'])
        ep=nusc.get('ego_pose',lidar['ego_pose_token'])
        image=cv2.imread(str(ROOT/'data/nuscenes'/cam['filename']))
        gt=[]
        for ann_token in sample['anns']:
            ann=nusc.get('sample_annotation',ann_token)
            cls=category_to_detection_name(ann['category_name'])
            if cls:gt.append(Box(ann['translation'],ann['size'],Quaternion(ann['rotation']),name=cls))
        fig,axes=plt.subplots(2,2,figsize=(17,10),gridspec_kw={'width_ratios':[2,1]})
        for row,raw in enumerate(outputs):
            pred=[Box(p['translation'],p['size'],Quaternion(p['rotation']),name=p['detection_name'],score=p['detection_score']) for p in raw[token] if p['detection_score']>=.25]
            canvas=image.copy()
            for boxes,color in [(gt,(70,220,70)),(pred,(30,150,255))]:
                for original in boxes:
                    box=copy.deepcopy(original);box.translate(-np.asarray(cp['translation']));box.rotate(Quaternion(cp['rotation']).inverse)
                    box.translate(-np.asarray(cc['translation']));box.rotate(Quaternion(cc['rotation']).inverse)
                    corners=box.corners()
                    if np.any(corners[2]<.2):continue
                    uv=view_points(corners,np.asarray(cc['camera_intrinsic']),normalize=True)[:2].T
                    if not np.any((uv[:,0]>=0)&(uv[:,0]<canvas.shape[1])&(uv[:,1]>=0)&(uv[:,1]<canvas.shape[0])):continue
                    pts=uv.astype(int)
                    for a,b in edges:cv2.line(canvas,tuple(pts[a]),tuple(pts[b]),color,2,cv2.LINE_AA)
            axes[row,0].imshow(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB));axes[row,0].axis('off')
            label='Pretrained' if row==0 else ('Selected epoch '+str(best))
            axes[row,0].set_title(label+' | green: GT, orange: prediction (score >= 0.25)')
            ax=axes[row,1]
            for boxes,color,labeltext in [(gt,'#2fa34a','GT'),(pred,'#e28a24','Prediction')]:
                for i,original in enumerate(boxes):
                    box=copy.deepcopy(original);box.translate(-np.asarray(ep['translation']));box.rotate(Quaternion(ep['rotation']).inverse)
                    corners=box.corners()[:,[2,3,7,6,2]]
                    ax.plot(-corners[1],corners[0],color=color,lw=1,label=labeltext if i==0 else None)
            ax.scatter([0],[0],marker='^',c='black');ax.set_xlim(-30,30);ax.set_ylim(-10,60)
            ax.set_aspect('equal');ax.grid(alpha=.25);ax.legend(loc='upper right')
            ax.set_xlabel('Right (m)');ax.set_ylabel('Forward (m)');ax.set_title('BEV boxes; no LiDAR input')
        fig.suptitle(name+' | fixed middle frame | '+token)
        fig.tight_layout();fig.savefig(str(run/(name+'_comparison.png')),dpi=140);plt.close(fig)
    print('Fixed-scene comparisons saved')
if __name__=='__main__':main()

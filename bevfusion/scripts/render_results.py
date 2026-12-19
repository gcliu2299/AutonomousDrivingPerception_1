"""Render fusion videos and same-frame comparisons using cached public camera frames."""
from pathlib import Path
import sys,json,copy,time,subprocess,hashlib,os,pickle
import numpy as np
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'bevformer'
sys.path.insert(0,str(BASE/'scripts'))
import render_dynamic as renderer
from PIL import Image,ImageDraw
import imageio_ffmpeg
OUT=ROOT/'results/mini_val_001';OUT.mkdir(parents=True,exist_ok=True)
def render(scene,frame,label):
    image=renderer.frame_image(scene,frame,0,0);draw=ImageDraw.Draw(image)
    draw.rectangle((990,0,2559,60),fill=renderer.BG)
    draw.text((1000,19),label,font=renderer.F21,fill=renderer.FG)
    return image
def replace_predictions(frame,predictions):
    f=copy.deepcopy(frame)
    f['predictions']=[dict(translation=b['translation'],size=b['size'],rotation=b['rotation'],name=b['detection_name'],score=b['detection_score']) for b in predictions[f['token']] if b['detection_score']>=.25]
    return f
def main():
    manifest=json.loads((BASE/'data/video_val/manifest.json').read_text())
    fusion=json.loads((OUT/'results_nusc.json').read_text())['results']
    infos=pickle.loads((ROOT/'cache/nuscenes_infos_val.pkl').read_bytes())['infos']
    z_axis={i['token']:(renderer.rotation(i['ego2global_rotation'])@renderer.rotation(i['lidar2ego_rotation']))[:,2] for i in infos}
    for token,boxes in fusion.items():
        for box in boxes:box['translation']=(np.asarray(box['translation'])-z_axis[token]*(box['size'][2]/2)).tolist()
    camera=json.loads((BASE/'results/mini_finetune_003/best_predictions.json').read_text())['results']
    all_tokens={f['token'] for s in manifest['scenes'] for f in s['frames']};assert set(fusion)==set(camera)==all_tokens
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();temp=ROOT/'tmp/video';temp.mkdir(parents=True,exist_ok=True)
    report=dict(status='rendering',box_origin_conversion='Follow official tools/visualize.py: subtract half height in LiDAR z before rendering; raw official evaluation JSON is unchanged',box_origin_reference='https://github.com/mit-han-lab/bevfusion/blob/db75150717a9462cb60241e36ba28d65f6908607/tools/visualize.py#L118-L119',score_threshold=.25,source_hz=2,encoded_fps=2,gpu_used_for_rendering=False,videos=[])
    for scene in manifest['scenes']:
        name=scene['name'];pending=temp/(name+'.mp4.part');dest=OUT/(name+'_fusion_camera_bev.mp4');started=time.perf_counter()
        command=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','2560x896','-r','2','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2','-f','mp4',str(pending)]
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE,stdout=subprocess.DEVNULL)
        try:
            for i,frame in enumerate(scene['frames']):
                current=replace_predictions(frame,fusion)
                image=render(scene,current,'BEVFusion | official pretrained | camera + LiDAR')
                process.stdin.write(image.tobytes())
                if i==len(scene['frames'])//2:
                    image.save(OUT/(name+'_fusion_preview.jpg'),quality=94)
                    old=render(scene,replace_predictions(frame,camera),'BEVFormer-Small | run 003 | best epoch 08 | camera only')
                    both=Image.new('RGB',(2560,1792));both.paste(old,(0,0));both.paste(image,(0,896));both.save(OUT/(name+'_bevformer_vs_fusion.jpg'),quality=94)
            process.stdin.close();error=process.stderr.read().decode(errors='replace');code=process.wait()
            if code:raise RuntimeError(error)
        except Exception:
            if process.poll() is None:process.kill();process.wait()
            raise
        frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(pending));assert frames==len(scene['frames']);assert abs(seconds-frames/2)<.51
        os.replace(pending,dest)
        item=dict(scene=name,frames=frames,seconds=seconds,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),render_seconds=time.perf_counter()-started,path=str(dest.relative_to(ROOT)))
        report['videos'].append(item);print('VIDEO VERIFIED',json.dumps(item),flush=True)
    report['status']='passed';(ROOT/'reports/visualization.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Fusion videos and comparisons complete.',flush=True)
if __name__=='__main__':main()

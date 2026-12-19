"""Render cached camera detections and MapTRv2 vectors without modifying HTML."""
from pathlib import Path
import argparse, bisect, hashlib, json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path[:0] = [str(PROJECT / 'bevfusion/scripts'), str(PROJECT / 'bevformer/scripts'), str(PROJECT / 'bevformer/.tools')]
from render_frequency4 import PastOnlyTracks
from render_dynamic import rotation, corners, clip_line, EDGES
import imageio_ffmpeg

OUT = ROOT / 'results/road_vehicle_overlay'
BUNDLE = PROJECT / 'bevfusion/data/frequency4/frames'
WIDTH, HEIGHT = 1280, 720
COLORS = {'divider': (71, 155, 255), 'boundary': (63, 224, 139)}
FONT = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 20)
SMALL = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
HTML = PROJECT / 'bevfusion/results/replay3d/3d-perception-replay.html'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def yaw(q):
    r = rotation(q)
    return float(np.arctan2(r[1, 0], r[0, 0]))

def load_inputs():
    metadata = read(ROOT / 'results/mini_mapping_001/frame_metadata.json')['frames']
    vectors_path = ROOT / 'results/mini_maptrv2_pretrained/evaluation/pts_bbox/nuscmap_results.json'
    predictions = {row['sample_token']: row['vectors'] for row in read(vectors_path)['results']}
    sd = read(PROJECT / 'bevfusion/data/frequency4/meta/sample_data.json')
    sizes = {row['filename']: (row['width'], row['height']) for row in sd if row['filename'].endswith('.jpg')}
    camera_inputs = {}
    for row in sd:
        if row['is_key_frame'] and '/CAM_' in row['filename']:
            camera_inputs.setdefault(row['sample_token'], []).append(row)
    scenes = {}
    for frame in metadata:
        rows = camera_inputs[frame['token']]
        assert len(rows) == 6
        # MapTR targets use the LiDAR-origin XY center and yaw on a horizontal plane.
        # The network predicts no elevation. Lift vectors to the reference ego ground
        # height instead of incorrectly using the elevated LiDAR sensor's Z plane.
        re = rotation(frame['ego2global_rotation'])
        rl = rotation(frame['lidar2ego_rotation'])
        center = re @ np.array(frame['lidar2ego_translation']) + frame['ego2global_translation']
        angle = float(np.arctan2((re @ rl)[1, 0], (re @ rl)[0, 0]))
        c, s = np.cos(angle), np.sin(angle)
        r2 = np.array([[c, -s], [s, c]])
        lines = []
        for vector in predictions[frame['token']]:
            name = vector['cls_name']
            if name not in COLORS or vector['confidence_level'] < .30:
                continue
            xy = np.asarray(vector['pts'], dtype=float)
            assert xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all()
            world_xy = xy @ r2.T + center[:2]
            world = np.column_stack([world_xy, np.full(len(xy), frame['ego2global_translation'][2])])
            # Verify the planar transform can recover the original network coordinates.
            assert np.max(np.abs((world_xy - center[:2]) @ r2 - xy)) < 1e-8
            lines.append({'class': name, 'score': vector['confidence_level'], 'points_global': world.tolist()})
        scenes.setdefault(frame['scene_name'], []).append({
            'sample_token': frame['token'], 'timestamp': frame['timestamp'],
            'available_at': max(frame['timestamp'], *(row['timestamp'] for row in rows)),
            'latest_camera_input_timestamp': max(row['timestamp'] for row in rows), 'lines': lines})
    for events in scenes.values():
        events.sort(key=lambda x: x['available_at'])
    return scenes, sizes, vectors_path

def project_segment(a, b, camera, k):
    re, rs = rotation(camera['ego_rotation']), rotation(camera['sensor_rotation'])
    center = re @ np.array(camera['sensor_translation']) + camera['ego_translation']
    w2c = (re @ rs).T
    a, b = w2c @ (a - center), w2c @ (b - center)
    if a[2] < .2 and b[2] < .2:
        return None
    if a[2] < .2:
        a = a + (b - a) * ((.2 - a[2]) / (b[2] - a[2]))
    if b[2] < .2:
        b = b + (a - b) * ((.2 - b[2]) / (a[2] - b[2]))
    pa, pb = k @ a, k @ b
    return clip_line(pa[:2] / pa[2], pb[:2] / pb[2], WIDTH, HEIGHT)

def render(camera, map_event, boxes, sizes, scene, elapsed):
    with Image.open(BUNDLE / camera['image']) as raw:
        image = raw.convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    native_w, native_h = sizes[camera['image'][len('images/'):]]
    k = np.array(camera['intrinsic'], dtype=float).copy()
    k[0] *= WIDTH / native_w
    k[1] *= HEIGHT / native_h
    visible_lines = 0
    if map_event is not None:
        for line in map_event['lines']:
            points = np.asarray(line['points_global'])
            visible = False
            for a, b in zip(points[:-1], points[1:]):
                segment = project_segment(a, b, camera, k)
                if segment:
                    draw.line(segment, fill=COLORS[line['class']], width=3)
                    visible = True
            visible_lines += int(visible)
    for box in boxes:
        points = corners(box).T
        color = (255, 170, 65)
        for ia, ib in EDGES:
            segment = project_segment(points[ia], points[ib], camera, k)
            if segment:
                draw.line(segment, fill=color, width=2)
    draw.text((15, 12), f'{scene}  |  {elapsed:.2f} s', font=FONT, fill='white', stroke_width=2, stroke_fill='black')
    result = Image.new('RGB', (WIDTH, HEIGHT + 48), (20, 25, 33))
    result.paste(image, (0, 0))
    footer = ImageDraw.Draw(result)
    for x, text, color in [(15, 'Divider', COLORS['divider']), (125, 'Road boundary', COLORS['boundary']), (310, 'Objects', (255, 170, 65))]:
        footer.text((x, HEIGHT + 13), text, fill=color, font=FONT)
    footer.text((445, HEIGHT + 15), 'Road updates ~2 Hz | Objects ~4 Hz | Past-only offline replay', fill=(220, 225, 235), font=SMALL)
    return result, visible_lines

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    free = __import__('shutil').disk_usage(ROOT).free / 2**30
    if free < 5:
        raise RuntimeError('S-drive free space is below 5 GiB; stop before rendering.')
    OUT.mkdir(parents=True, exist_ok=True)
    html_before = digest(HTML)
    maps, sizes, vector_path = load_inputs()
    manifest = read(BUNDLE / 'manifest.json')
    detections = read(PROJECT / 'bevfusion/results/frequency4/detections.json')['results']
    (OUT / 'road_events.json').write_text(json.dumps({'model': 'MapTRv2 R50 24ep pretrained', 'coordinate_frame': 'global XYZ', 'height': 'Reference ego ground height; horizontal planar display assumption', 'score_threshold': .30, 'classes': list(COLORS), 'scenes': maps}, separators=(',', ':')), encoding='utf-8')
    report = {'status': 'preview' if args.preview_only else 'rendering', 'gpu_used': False, 'new_inference': False, 'training': False, 'gt_map_used': False, 'future_map_used': False, 'future_detection_used': False, 'html_modified': False, 'html_sha256_before': html_before, 's_free_gib_before': free, 'source_predictions_sha256': digest(vector_path), 'road_inference_hz': 2, 'object_inference_hz': 4, 'source_image_size': [640, 360], 'output_image_size': [WIDTH, HEIGHT + 48], 'videos': []}
    for scene in manifest['scenes']:
        started = time.perf_counter()
        frames, events = scene['frames'], maps[scene['name']]
        times = [e['available_at'] for e in events]
        tracker, di = PastOnlyTracks(), 0
        output = OUT / (scene['name'] + '_front_roads_objects.mp4')
        pending = output.with_suffix('.mp4.part')
        process = None
        if not args.preview_only:
            process = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT+48}', '-r', str(scene['actual_camera_rate_hz']), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '2', '-movflags', '+faststart', '-f', 'mp4', str(pending)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        ages, seen, n = [], [], 0
        try:
            for i, frame in enumerate(frames):
                camera = frame['cameras']['CAM_FRONT']
                t = camera['timestamp']
                while di < len(scene['detection_frames']) and scene['detection_frames'][di]['timestamp'] <= t:
                    event = scene['detection_frames'][di]
                    assert all(c['timestamp'] <= event['timestamp'] for c in event['cameras'].values())
                    tracker.update(detections[event['token']], event['timestamp'])
                    di += 1
                mi = bisect.bisect_right(times, t) - 1
                me = events[mi] if mi >= 0 else None
                if me:
                    assert me['available_at'] <= t and me['latest_camera_input_timestamp'] <= t
                    ages.append((t - me['timestamp']) / 1000)
                preview = i in [0, len(frames)//2, len(frames)-1]
                if args.preview_only and not preview:
                    continue
                image, count = render(camera, me, tracker.at(t), sizes, scene['name'], (t - frames[0]['timestamp']) / 1e6)
                seen.append(count)
                if preview:
                    image.save(OUT / (scene['name'] + f'_preview_{i:03d}.jpg'), quality=94)
                if process:
                    process.stdin.write(image.tobytes())
                n += 1
                if n % 75 == 0:
                    print('RENDER', scene['name'], n, '/', len(frames), flush=True)
            if process:
                process.stdin.close()
                err = process.stderr.read().decode(errors='replace')
                if process.wait():
                    raise RuntimeError(err)
                count, duration = imageio_ffmpeg.count_frames_and_secs(str(pending))
                assert count == len(frames)
                assert abs(duration - count / scene['actual_camera_rate_hz']) < .15
                os.replace(pending, output)
            report['videos'].append({'scene': scene['name'], 'rgb_frames': len(frames), 'rendered_frames': n, 'map_events': len(events), 'encoded_fps': scene['actual_camera_rate_hz'], 'source_timestamp_span_seconds': (frames[-1]['timestamp'] - frames[0]['timestamp']) / 1e6, 'max_map_age_ms': max(ages), 'median_map_age_ms': float(np.median(ages)), 'visible_road_lines_min': min(seen), 'visible_road_lines_max': max(seen), 'render_seconds': time.perf_counter() - started, 'output': output.name if process else None, 'bytes': output.stat().st_size if process else None, 'sha256': digest(output) if process else None})
        finally:
            if process and process.poll() is None:
                process.kill()
                process.wait()
    assert digest(HTML) == html_before, 'User HTML changed during rendering; inspect before integration.'
    report.update(status='preview_ready' if args.preview_only else 'completed', html_sha256_after=digest(HTML))
    (ROOT / 'reports/road_vehicle_overlay.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()

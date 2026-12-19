"""Add cached MapTRv2 road overlays to the user's current replay HTML."""
from pathlib import Path
import hashlib, json, math, re
import numpy as np
from render_road_vehicle_overlay import ROOT, PROJECT, HTML, BUNDLE, read, yaw, digest

EXPECTED_BASE = 'ad07af909ceae00060e1a3b40efcaf50f8113949f1c565d8846236cc8d5d9644'
base = HTML.read_bytes()
assert hashlib.sha256(base).hexdigest() == EXPECTED_BASE, 'The user HTML changed. Inspect and rebase instead of overwriting it.'
backup = ROOT / 'cache/html_before_roads/3d-perception-replay.html'
backup.parent.mkdir(parents=True, exist_ok=True)
if backup.exists():
    assert backup.read_bytes() == base
else:
    backup.write_bytes(base)
text = base.decode('utf-8-sig')
assert 'id="road-data"' not in text
bundle = read(ROOT / 'results/road_vehicle_overlay/road_events.json')
manifest = read(BUNDLE / 'manifest.json')
packed = {'model': bundle['model'], 'score_threshold': .30, 'classes': bundle['classes'], 'source': 'Actual saved MapTRv2 predictions, not Ground Truth', 'inference_hz': 2, 'flat_ground_display': True, 'scenes': {}}
for scene in manifest['scenes']:
    first = scene['frames'][0]
    origin = np.array(first['ego_pose']['translation'][:2])
    angle = yaw(first['ego_pose']['rotation'])
    c, s = math.cos(angle), math.sin(angle)
    events = []
    for event in bundle['scenes'][scene['name']]:
        lines = []
        for line in event['lines']:
            xy = np.asarray(line['points_global'])[:, :2] - origin
            points = np.column_stack([s * xy[:, 0] - c * xy[:, 1], c * xy[:, 0] + s * xy[:, 1]])
            assert np.isfinite(points).all()
            lines.append({'cls': line['class'], 'p': np.round(points, 5).tolist(), 'score': round(line['score'], 5)})
        events.append({'t': (event['available_at'] - first['timestamp']) / 1e6, 'sample': event['sample_token'], 'lines': lines})
    packed['scenes'][scene['name']] = events
payload = json.dumps(packed, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
needle = '<button id="velocity-toggle"'
assert text.count(needle) == 1
text = text.replace(needle, '<button id="roads-toggle" type="button" aria-pressed="true" title="Hide predicted road lines">Hide roads</button>' + needle)
needle = "const DATA=JSON.parse(document.getElementById('replay-data').textContent);"
assert text.count(needle) == 1
text = text.replace(needle, needle + "\nconst ROAD_DATA=JSON.parse(document.getElementById('road-data').textContent);")
needle = 'const materials=Object.keys(DATA.materials)'
assert text.count(needle) == 1
road_code = '''const roadGroup=new THREE.Group();world.add(roadGroup);
let showRoads=true,roadKey='';
const roadMaterials={divider:new THREE.MeshBasicMaterial({color:0x479bff,side:THREE.DoubleSide}),boundary:new THREE.MeshBasicMaterial({color:0x3fe08b,side:THREE.DoubleSide})};
function updateRoads(scene,time){
 const events=ROAD_DATA.scenes[scene.name]||[];
 let index=previous(events,time);
 if(!events.length||events[index].t>time)index=-1;
 const key=scene.name+':'+index;
 roadGroup.visible=showRoads;
 if(key===roadKey)return;
 roadKey=key;
 for(const child of [...roadGroup.children]){roadGroup.remove(child);child.geometry.dispose();}
 const event=index>=0?events[index]:null;
 canvas.dataset.roadSample=event?event.sample:'';
 canvas.dataset.roadScene=scene.name;
 canvas.dataset.roadLines=String(event?event.lines.length:0);
 if(!event)return;
 for(const line of event.lines){
  const vertices=[],width=line.cls==='boundary'?.12:.08;
  for(let i=1;i<line.p.length;i++){
   const a=line.p[i-1],b=line.p[i],dx=b[0]-a[0],dz=-(b[1]-a[1]),length=Math.hypot(dx,dz);
   if(length<1e-5)continue;
   const nx=-dz/length*width/2,nz=dx/length*width/2;
   const p=[a[0]+nx,.025,-a[1]+nz],q=[a[0]-nx,.025,-a[1]-nz],r=[b[0]+nx,.025,-b[1]+nz],s=[b[0]-nx,.025,-b[1]-nz];
   vertices.push(...p,...q,...r,...r,...q,...s);
  }
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  roadGroup.add(new THREE.Mesh(geometry,roadMaterials[line.cls]));
 }
}
'''
text = text.replace(needle, road_code + needle)
needle = 'const scene=DATA.scenes[selected],host=egoAt(scene,t);'
assert text.count(needle) == 1
text = text.replace(needle, needle + '\n updateRoads(scene,t);')
needle = "$('velocity-toggle').addEventListener('click'"
assert text.count(needle) == 1
handler = "$('roads-toggle').addEventListener('click',()=>{showRoads=!showRoads;$('roads-toggle').textContent=showRoads?'Hide roads':'Show roads';$('roads-toggle').setAttribute('aria-pressed',String(showRoads));$('roads-toggle').title=showRoads?'Hide predicted road lines':'Show predicted road lines';update();});\n"
text = text.replace(needle, handler + needle)
needle = '<script id="replay-data"'
assert text.count(needle) == 1
text = text.replace(needle, '<script id="road-data" type="application/json">' + payload + '</script>\n' + needle)
# Keep the user's controls together on narrow screens after adding a fourth toggle.
text = text.replace('</style>', '@media(min-width:781px) and (max-width:1080px){header{height:106px;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:8px 12px;padding:10px 14px}h1{font-size:15px;white-space:nowrap}#view-controls{grid-column:1/-1;justify-self:end}#view-controls button{width:112px;font-size:12px;padding:8px 7px}#stage{height:calc(100vh - 186px)}}\n@media(max-width:780px){#view-controls button{width:112px}}\n@media(max-width:500px){#view-controls{width:100%}#view-controls button{width:0;flex:1;min-width:0;font-size:11px}}\n</style>')
# Preserve the original embedded replay JSON and Three.js library exactly.
old_blocks = re.findall(r'<script([^>]*)>([\s\S]*?)</script>', base.decode('utf-8-sig'))
new_blocks = re.findall(r'<script([^>]*)>([\s\S]*?)</script>', text)
assert old_blocks[0][1] == new_blocks[0][1]
assert next(body for attrs,body in old_blocks if 'id="replay-data"' in attrs) == next(body for attrs,body in new_blocks if 'id="replay-data"' in attrs)
for name, events in packed['scenes'].items():
    assert events and all(events[i]['t'] <= events[i+1]['t'] for i in range(len(events)-1))
pending = HTML.with_suffix('.html.part')
pending.write_bytes(text.encode('utf-8'))
pending.replace(HTML)
report = {'status': 'patched_pending_browser_verification', 'base_sha256': EXPECTED_BASE, 'output_sha256': digest(HTML), 'backup': str(backup), 'output': str(HTML), 'source': 'User-modified latest HTML', 'replay_data_unchanged': True, 'three_library_unchanged': True, 'ground_truth_used': False, 'future_map_used': False, 'crosswalks_displayed': False, 'road_counts': {name: len(events) for name,events in packed['scenes'].items()}, 'road_payload_bytes': len(payload.encode()), 'note': 'Offline display-time alignment; model inference completion latency is not simulated.'}
(ROOT / 'reports/road_html_integration.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))

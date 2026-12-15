"""Export local browser data and the three UTF-8 CSVs. Inputs are never changed."""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from motion_metrics import _detect_motion_beats, BEAT_TOLERANCE_S


def match_indices(music, moves):
    """Follow the scorer's one-to-one DP, retaining matched indices for drawing."""
    # Each entry is (count, negative cost, last step, tuple of index pairs).
    zero = (0, 0.0, 0, ())
    prev = [zero] * (len(moves)+1)
    for i,t in enumerate(music):
        line = [zero]
        for j,u in enumerate(moves):
            above, left, diag = prev[j+1], line[j], prev[j]
            options = [(above[0],above[1],0,above[3]),(left[0],left[1],1,left[3])]
            error = abs(t-u)
            if error <= BEAT_TOLERANCE_S + 1e-12:
                options.append((diag[0]+1,diag[1]-error,2,diag[3]+((i,j),)))
            line.append(max(options))
        prev = line
    return prev[-1][3]

base = Path(__file__).resolve().parents[1]
dat, scoring = base/'data', base/'scoring'
order = ['E08','E10','E09','E03','E02','E15','E12','E11','E07','E13']

# Translate only the display copy. The original prompts in manifest.json
# identify the research inputs, and repeated prompts share one translation.
DISPLAY_PROMPTS = {
    '跳 Hip-Hop，突出身体律动。': 'Give it a full-body hip-hop groove.',
    '跳 Popping，突出短促重音。': 'Try popping with short, sharp hits.',
    '跳 Locking，动作干脆利落。': 'Keep the locking moves crisp and clean.',
    '跳 Street Jazz，动作流畅舒展。': 'Use broad, flowing street jazz moves.',
    '跳 Breaking，突出爆发力和节奏感。': 'Hit the beat with explosive breaking moves.',
    '跳 House，保持轻快连续的脚步律动。': 'Keep the house footwork light and flowing.',
    '跳 Waacking，突出手臂节奏和利落停顿。': 'Try waacking with rhythmic arm swings and sharp stops.',
    '慵懒的 hip-hop，动作松弛，幅度小。': 'Keep it relaxed with small hip-hop moves.',
    '节拍更利落，幅度大，短促卡拍。': 'Go big and hit the beat with sharp accents.',
    '节拍更利落，短促卡拍。': 'Hit the beat with short, crisp accents.',
    '动作松弛柔和，幅度小，保持连续律动。': 'Keep a steady groove with small, relaxed movements.',
    '动作舒展，幅度大，有力量感。': 'Use big, powerful movements with full extension.',
    '动作轻快流畅，幅度小，节奏柔和。': 'Keep the moves small and fluid with a gentle rhythm.',
    '动作舒缓放松，重心稳定，流畅衔接。': 'Stay relaxed and balanced with smooth transitions.',
    '节奏干脆利落，重拍处做短停和卡拍。': 'Pause briefly on the strong beats.',
}

def display_case(case):
    prompts = {k: dict(p, text=DISPLAY_PROMPTS[p['text']])
               for k, p in case['prompts'].items()}
    return dict(case, prompts=prompts)

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

meta = read(scoring/'manifest.json')
cases = {c['id']:display_case(c) for c in meta['cases']}
beats = read(scoring/'beats.json')['beats']
wave = read(dat/'waves.json')
header, *features = map(json.loads,(dat/'features.jsonl').read_text().splitlines())
assert header['manifest_sha256'] == hashlib.sha256((scoring/'manifest.json').read_bytes()).hexdigest()
feat = {(x['seed'],x['case_id'],x['condition']): x for x in features}
values, tracks = {}, {}
picks, extra, allrows = [], [], []
for seed in [42,43]:
    with (dat/f'seed{seed}.csv').open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        rows = {(r['case_id'], r['condition']):r for r in reader}
    assert len(rows)==49
    for cid in order+[k for k in cases if k not in order]:
        case = cases[cid]
        metrics = values.setdefault(str(seed),{}).setdefault(cid,{})
        for k in ['A','B',*case['prompts']]:
            row = rows[cid,k]
            s = {x:float(row[x]) if row[x] else None for x in cols[2:-3]}
            assert all(v is None or math.isfinite(v) for v in s.values())
            with np.load(scoring/f'seed{seed}/{cid}_{k}.npz',allow_pickle=False) as a:
                j = a['joints'].astype(np.float64)
                assert j.shape==(600,24,3)
                mask = np.array(a['anchor_mask'],bool).reshape(-1) if k!='A' else None
            vel = np.diff(j,axis=0)*30
            s['speed']=float(np.linalg.norm(vel,axis=2).mean())
            s['extension']=float(np.linalg.norm(j[:,[7,8,10,11,20,21,22,23]]-j[:,:1],axis=2).mean())
            s['fixed_share']=s['anchor_frame_count']/600 if k!='A' else None
            intervals=[]
            if k!='A':
                clips=feat[seed,cid,k]['clips']
                s['segments']=len(clips)
                intervals=[[a,b] for _,a,b,g in clips]
                out=np.zeros(600,bool)
                for a,b in intervals:
                    out[a:b]=True
                assert np.array_equal(mask,out)
            metrics[k]=s
            filename=f'media/{k}/{cid}_{k}.mp4'
            shown = seed==42 and cid in order
            item=dict(order=order.index(cid)+1 if cid in order else '',seed=seed,video=filename if shown else '',
                      source_id=case['source_id'],source_start_s=case['source_start_s'],source_end_s=case['source_end_s'],
                      instruction=case['prompts'].get(k,{}).get('text',''),**row,
                      speed_m_s=s['speed'],limb_distance_m=s['extension'],segments=s.get('segments',''))
            allrows.append(item)
            if shown:
                assert (base/filename).is_file() and (base/f'posters/{cid}_{k}.jpg').is_file()
                (extra if k=='C2' else picks).append(item)
                accents=_detect_motion_beats(vel,30)
                assert len(accents)==int(s['motion_beat_count'])
                matches = match_indices(beats[cid],accents)
                assert len(matches)==int(s['matched_beat_count']), (cid,k,len(matches))
                tracks.setdefault(cid,{})[k]=dict(intervals=intervals,accents=accents.round(5).tolist(),matches=matches)
assert len(picks)==30 and len(extra)==4 and len(allrows)==98
assert all(len(wave[i])==256 for i in order)
for name,items in [('selected',picks),('additional',extra),('all',allrows)]:
    with (dat/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
out=dict(order=order,cases=cases,scores=values,tracks=tracks,beats=beats,waves=wave)
(dat/'page.js').write_text('window.C3DATA='+json.dumps(out,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n', encoding='utf-8')
print('Video rows:',len(picks),'+',len(extra),'· Evaluation rows:',len(allrows))

# Keep each visible 24-joint source sequence once. The viewer reads the exact
# float32 positions from these embedded buffers, including under file://.
import base64
skeletons = {}
for cid in order:
    for condition in ['A', 'B', *cases[cid]['prompts']]:
        name = cid + '_' + condition
        with np.load(scoring / 'seed42' / (name + '.npz'), allow_pickle=False) as clip:
            joints = clip['joints']
            packed = joints.astype('<f4')
            assert np.array_equal(packed, joints)
            payload = base64.b64encode(packed.tobytes()).decode('ascii')
            key = 'A' if condition == 'A' else name
            assert skeletons.setdefault(key, payload) == payload
(base/'stage'/'skeletons.js').write_text('window.C3JOINTS='+json.dumps(skeletons,separators=(',',':'))+';\n',encoding='utf-8')

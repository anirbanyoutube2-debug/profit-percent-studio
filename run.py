#!/usr/bin/env python3
"""Pick the next unpublished script in queue/<kind>/, build it, publish it as a GitHub Release (video.mp4 + meta in the notes).
A script that fails to build is recorded as failed and skipped, so one bad script never blocks posting.
Growth tweaks applied at build time: the hook is fully on screen from the first frame, and Shorts end with a follow call-to-action."""
import json, subprocess, sys, os
from pathlib import Path
import studio

# the first scene is shown already animated-in, so frame 1 is not blank (the swipe decision happens in the first second)
for _k, _fn in list(studio.SCENES.items()):
    def _mk(fn):
        def wrapped(g, P, t, dur):
            return fn(g, P, t + (1.2 if P.get('_first') else 0), dur)
        return wrapped
    studio.SCENES[_k] = _mk(_fn)

CTA = {"say": "Follow Profit Percent for more money tips.", "mood": "happy", "gap": 0.2,
       "scene": {"type": "big", "top": "ENJOYING THIS?", "main": "FOLLOW", "sub": "FOR DAILY MONEY MATH", "color": "gold", "size": 210}}

NUM_KEYS = {'size', 'strike', 'decimals', 'from', 'hl'}
def clean(o):
    # AI-written scripts sometimes put words where numbers belong (e.g. size: "large"); drop those so defaults apply
    if isinstance(o, dict):
        for k in list(o):
            v = o[k]
            if k in NUM_KEYS and (isinstance(v, bool) or not isinstance(v, (int, float))): del o[k]
            else: clean(v)
    elif isinstance(o, list):
        for x in o: clean(x)

def prepare(src: Path, dst: Path) -> Path:
    s = json.loads(src.read_text())
    for _sent in s['sentences']: clean(_sent['scene'])
    s['lead'] = 0.02
    if s['sentences']:
        s['sentences'][0]['scene'] = dict(s['sentences'][0]['scene'], _first=True)
    if s.get('format', 'short') == 'short' and 'follow' not in s['sentences'][-1]['say'].lower():
        s['sentences'].append(CTA)
    dst.write_text(json.dumps(s)); return dst

if __name__ == '__main__':
    kind = sys.argv[1]
    state = Path('state/published.json'); done = set(json.loads(state.read_text())) if state.exists() else set()
    todo = [q for q in sorted(Path('queue', kind).glob('*.json')) if f'{kind}/{q.stem}' not in done]
    if not todo:
        print('QUEUE EMPTY for', kind, '- add more scripts'); sys.exit(0)
    out = Path('out'); tmp = Path('tmp_script.json')
    for q in todo[:3]:
        key = f'{kind}/{q.stem}'
        try:
            studio.build(str(prepare(q, tmp)), str(out))
            meta = json.loads((out / 'meta.json').read_text()); tag = f"{kind}-{q.stem}"
            if os.environ.get('NO_RELEASE'): print('BUILT (no release)', tag); break
            subprocess.run(['gh', 'release', 'create', tag, str(out / 'video.mp4'), '--title', meta['title'], '--notes', json.dumps(meta, ensure_ascii=False)], check=True)
            done.add(key); print('RELEASED', tag); break
        except Exception as e:
            print('FAILED', key, e); done.add('failed:' + key); done.add(key)
    state.parent.mkdir(exist_ok=True); state.write_text(json.dumps(sorted(done), indent=1))

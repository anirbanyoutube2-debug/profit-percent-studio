#!/usr/bin/env python3
"""Pick the next unpublished script in queue/<kind>/, build it, publish it as a GitHub Release (video.mp4 + meta in the notes).
A script that fails to build is recorded as failed and skipped, so one bad script never blocks posting."""
import json, subprocess, sys, os
from pathlib import Path
kind = sys.argv[1]
state = Path('state/published.json'); done = set(json.loads(state.read_text())) if state.exists() else set()
todo = [q for q in sorted(Path('queue', kind).glob('*.json')) if f'{kind}/{q.stem}' not in done]
if not todo:
    print('QUEUE EMPTY for', kind, '- add more scripts'); sys.exit(0)
out = Path('out')
for q in todo[:3]:
    key = f'{kind}/{q.stem}'
    try:
        subprocess.run([sys.executable, 'studio.py', 'build', str(q), str(out)], check=True)
        meta = json.loads((out / 'meta.json').read_text()); tag = f"{kind}-{q.stem}"
        subprocess.run(['gh', 'release', 'create', tag, str(out / 'video.mp4'), '--title', meta['title'], '--notes', json.dumps(meta, ensure_ascii=False)], check=True)
        done.add(key); print('RELEASED', tag); break
    except Exception as e:
        print('FAILED', key, e); done.add('failed:' + key); done.add(key)
state.parent.mkdir(exist_ok=True); state.write_text(json.dumps(sorted(done), indent=1))

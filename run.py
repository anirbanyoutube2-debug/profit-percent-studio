#!/usr/bin/env python3
"""Pick the next unpublished script in queue/<kind>/, build it, publish it as a GitHub Release (video.mp4 + meta in the notes)."""
import json, subprocess, sys, os
from pathlib import Path
kind = sys.argv[1]
state = Path('state/published.json'); done = set(json.loads(state.read_text())) if state.exists() else set()
todo = [q for q in sorted(Path('queue', kind).glob('*.json')) if f'{kind}/{q.stem}' not in done]
if not todo:
    print('QUEUE EMPTY for', kind, '- add more scripts'); sys.exit(0)
q = todo[0]; out = Path('out'); subprocess.run([sys.executable, 'studio.py', 'build', str(q), str(out)], check=True)
meta = json.loads((out / 'meta.json').read_text()); tag = f"{kind}-{q.stem}"
subprocess.run(['gh', 'release', 'create', tag, str(out / 'video.mp4'), '--title', meta['title'], '--notes', json.dumps(meta, ensure_ascii=False)], check=True)
done.add(f'{kind}/{q.stem}'); state.parent.mkdir(exist_ok=True); state.write_text(json.dumps(sorted(done), indent=1)); print('RELEASED', tag)

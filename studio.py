#!/usr/bin/env python3
"""Profit Percent studio: script.json -> finished MP4 (voice, lip-synced mascot, animated scenes, captions, music).

  python studio.py build queue/short/xxx.json out_dir
Needs: python3.10+, numpy, scipy, pillow, kokoro-onnx, ffmpeg, fonts-inter.
"""
import json, math, re, subprocess, sys, os, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

SR = 24000
FONT = '/usr/share/fonts/opentype/inter/Inter-%s.otf'
KDIR = Path(os.environ.get('KOKORO_DIR', Path.home() / '.faceless-shorts/kokoro'))
KURL = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
COL = dict(navy=(10, 16, 36), navy2=(22, 34, 72), card=(28, 42, 88), gold=(255, 200, 40), green=(60, 220, 140),
           red=(255, 90, 90), white=(245, 247, 255), grey=(150, 162, 196), cyan=(80, 200, 255), purple=(170, 130, 255))
C = lambda n: COL.get(n, COL['white']) if isinstance(n, str) else tuple(n)
clamp = lambda x, a=0.0, b=1.0: max(a, min(b, x))
ease = lambda x: 1 - (1 - clamp(x)) ** 3
seg = lambda t, a, b: clamp((t - a) / (b - a))
def pop(x):
    x = clamp(x)
    return 1 + 0.35 * math.sin(x * math.pi) * (1 - x) if x < 1 else 1

_fc = {}
def F(wt, size):
    k = (wt, int(size))
    if k not in _fc:
        for pth in (FONT % wt, '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
            try: _fc[k] = ImageFont.truetype(pth, int(size)); break
            except OSError: continue
    return _fc[k]

# ------------------------------------------------------------------ voice
def synth(script, work):
    for n in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
        p = KDIR / n
        if not p.exists() or p.stat().st_size < 1_000_000:
            KDIR.mkdir(parents=True, exist_ok=True); print('downloading', n, flush=True); urllib.request.urlretrieve(KURL + n, p)
    from kokoro_onnx import Kokoro
    k = Kokoro(str(KDIR / 'kokoro-v1.0.onnx'), str(KDIR / 'voices-v1.0.bin'))
    def trim(x):
        idx = np.where(np.abs(x) > .008)[0]
        return x if not len(idx) else x[max(0, idx[0] - 240): idx[-1] + 720]
    t = script.get('lead', 0.3); parts = [np.zeros(int(t * SR))]; out = []
    for s in script['sentences']:
        x = trim(np.asarray(k.create(s['say'], voice=script.get('voice', 'af_heart'), speed=script.get('speed', 1.03), lang='en-us')[0], dtype=np.float64))
        d = len(x) / SR; out.append(dict(s, start=t, end=t + d)); parts.append(x)
        g = s.get('gap', 0.35); parts.append(np.zeros(int(g * SR))); t += d + g
    parts.append(np.zeros(int(script.get('outro', 0.9) * SR)))
    y = np.concatenate(parts); y = y / max(1e-6, np.abs(y).max()) * 0.9
    wavfile.write(work / 'voice.wav', SR, (y * 32767).astype(np.int16))
    return out, len(y) / SR, y

def music(n, voice):
    t = np.arange(n) / SR; m = np.zeros(n); chords = [(220, 261.6, 329.6), (174.6, 220, 261.6), (261.6, 329.6, 392), (196, 246.9, 293.7)]
    seg_n = int(SR * 3.7)
    for i in range(0, n, seg_n):
        ch = chords[(i // seg_n) % 4]; tt = np.arange(min(seg_n, n - i)) / SR
        env = np.minimum(1, tt / .6) * np.minimum(1, (seg_n / SR - tt) / .6)
        for f in ch: m[i:i + len(tt)] += np.sin(2 * np.pi * f * tt) * env * .3 + np.sin(2 * np.pi * f * 2 * tt) * env * .05
    m *= 0.15 / np.abs(m).max(); m *= np.minimum(1, t / 1.0) * np.minimum(1, (n / SR - t) / 1.2)
    y = voice + m; return y / max(1, np.abs(y).max() / .95)

# ------------------------------------------------------------------ canvas
class G:
    """one frame + a stage rectangle that scenes draw into with fractional coordinates"""
    def __init__(s, img, fmt):
        s.img = img; s.d = ImageDraw.Draw(img); s.fmt = fmt; s.sx, s.sy, s.sw, s.sh = fmt['stage']; s.u = min(s.sw / 720, s.sh / 700)
    X = lambda s, f: s.sx + s.sw * f
    Y = lambda s, f: s.sy + s.sh * f
    def text(s, fx, fy, t, wt, size, col, alpha=1.0, anchor='mm', scale=1.0, stroke=0, maxw=.94):
        if alpha <= .02 or not t: return
        col = C(col); sz = size * s.u * scale; f = F(wt, max(8, sz))
        while maxw and f.getlength(t) > maxw * s.sw / (1 if scale <= 1 else scale) and sz > 14: sz -= 4; f = F(wt, sz)
        x, y = s.X(fx), s.Y(fy)
        if alpha >= .98: s.d.text((x, y), t, font=f, fill=col, anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0)); return
        bb = f.getbbox(t, anchor=anchor); pad = stroke + 6; w, h = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
        lay = Image.new('RGBA', (w, h), (0, 0, 0, 0)); ImageDraw.Draw(lay).text((pad - bb[0], pad - bb[1]), t, font=f, fill=col + (int(255 * alpha),), anchor=anchor, stroke_width=stroke, stroke_fill=(0, 0, 0, int(255 * alpha)))
        s.img.paste(lay, (int(x + bb[0] - pad), int(y + bb[1] - pad)), lay)
    def rr(s, a, b, c, d, r, fill, outline=None, w=0):
        s.d.rounded_rectangle((s.X(a), s.Y(b), s.X(c), s.Y(d)), int(r * s.u), fill=C(fill), outline=C(outline) if outline else None, width=w)

# ------------------------------------------------------------------ scenes (t = seconds since scene start, dur = scene length)
def sc_big(g, P, t, dur):
    col = P.get('color', 'gold'); k = ease(seg(t, .1, .7))
    g.text(.5, .17, P.get('top', ''), 'ExtraBold', 48, 'grey', alpha=ease(seg(t, 0, .4)))
    g.text(.5, .5, P.get('main', ''), 'Black', P.get('size', 230), col, alpha=k, scale=(.8 + .2 * k) * pop(seg(t, .1, .9)))
    g.text(.5, .84, P.get('sub', ''), 'Black', 50, P.get('subcolor', 'white'), alpha=ease(seg(t, .9, 1.4)))

def sc_lines(g, P, t, dur):
    L = P['lines']; n = len(L); step = min(0.9, max(.35, (dur * .7) / n))
    for i, ln in enumerate(L):
        k = ease(seg(t, .15 + i * step, .5 + i * step))
        g.text(.5, .5 - (n - 1) * .11 + i * .22, ln if isinstance(ln, str) else ln[0], 'Black', P.get('size', 84), 'white' if isinstance(ln, str) else ln[1], alpha=k, scale=.85 + .15 * k)

def sc_compare(g, P, t, dur):
    for i, side in enumerate(('left', 'right')):
        c = P[side]; k = ease(seg(t, .2 + .7 * i, .8 + .7 * i)); h = .62 * k
        x0, x1 = (.04, .48) if i == 0 else (.52, .96)
        if k > .05: g.rr(x0, .14, x1, .14 + h, 28, 'card', c.get('color', 'cyan'), 6)
        if k > .8:
            cx = (x0 + x1) / 2
            g.text(cx, .27, c.get('label', ''), 'ExtraBold', 36, 'grey', maxw=.4)
            g.text(cx, .45, c.get('value', ''), 'Black', c.get('size', 92), c.get('color', 'cyan'), maxw=.4)
            g.text(cx, .62, c.get('note', ''), 'ExtraBold', 30, 'white', maxw=.4)
    if t > 1.0: g.text(.5, .87, P.get('vs', ''), 'Black', 52, 'white', alpha=ease(seg(t, 1, 1.4)))

def sc_bars(g, P, t, dur):
    g.text(.5, .08, P.get('title', ''), 'ExtraBold', 40, 'grey')
    items = P['items']; mx = max(i['value'] for i in items); n = len(items); bh = min(.16, .7 / n)
    for i, it in enumerate(items):
        k = ease(seg(t, .3 + i * .6, 1.1 + i * .6)); y = .2 + i * (bh + .05)
        w = (.5 * it['value'] / mx) * k
        g.rr(.04, y, .04 + max(.01, w), y + bh, 18, it.get('color', 'cyan'))
        g.text(.06, y + bh / 2, it['label'], 'Black', 32, 'navy', anchor='lm', maxw=.4) if w > .22 else g.text(.06 + w + .02, y + bh / 2, it['label'], 'Black', 30, 'white', anchor='lm', maxw=.4)
        if k > .7: g.text(.96, y + bh / 2, it.get('display', str(it['value'])), 'Black', 52, it.get('color', 'cyan'), anchor='rm', alpha=ease(seg(t, .9 + i * .6, 1.3 + i * .6)), maxw=.3)

def sc_steps(g, P, t, dur):
    g.text(.5, .08, P.get('title', ''), 'Black', 50, 'gold')
    L = P['items']; n = len(L); step = max(.5, (dur * .75) / n)
    for i, s in enumerate(L):
        k = ease(seg(t, .3 + i * step, .7 + i * step)); y = .22 + i * (.7 / max(n, 3))
        if k > .02:
            g.d.ellipse((g.X(.06), g.Y(y) - 30 * g.u * k, g.X(.06) + 60 * g.u * k, g.Y(y) + 30 * g.u * k), fill=C(P.get('color', 'gold')))
            g.text(.06 + 30 * g.u / g.sw, y, str(i + 1), 'Black', 34, 'navy', alpha=k)
            g.text(.17, y, s, 'Black', 44, 'white', anchor='lm', alpha=k, maxw=.78)

def sc_myth(g, P, t, dur):
    k1 = ease(seg(t, .2, .8)); g.text(.5, .12, 'MYTH', 'Black', 44, 'red', alpha=k1)
    g.rr(.04, .2, .96, .2 + .26 * k1, 26, 'card', 'red', 5)
    if k1 > .8: g.text(.5, .33, P['myth'], 'Black', 46, 'white', maxw=.86)
    ts = P.get('strike', max(1.8, dur * .35))
    if t > ts:
        f = ease(seg(t, ts, ts + .35)); y = g.Y(.33); g.d.line((g.X(.08), y, g.X(.08 + .84 * f), y), fill=C('red'), width=int(9 * g.u))
    tf = ts + .5
    if t > tf:
        k2 = ease(seg(t, tf, tf + .6)); g.text(.5, .56, 'FACT', 'Black', 44, 'green', alpha=k2)
        g.rr(.04, .63, .96, .63 + .3 * k2, 26, 'card', 'green', 5)
        if k2 > .8: g.text(.5, .78, P['fact'], 'Black', 46, 'white', maxw=.86)

def sc_equation(g, P, t, dur):
    parts = P['parts']; g.text(.5, .1, P.get('title', ''), 'ExtraBold', 44, 'grey')
    sz = P.get('size', 110) * g.u; ws = [F('Black', sz).getlength(str(p[0] if isinstance(p, list) else p)) for p in parts]; gap = 24 * g.u
    sc = min(1, (g.sw * .94) / (sum(ws) + gap * (len(ws) - 1))); x = g.X(.5) - (sum(ws) + gap * (len(ws) - 1)) * sc / 2
    for i, p in enumerate(parts):
        txt, col = (p[0], p[1]) if isinstance(p, list) else (p, 'white'); k = ease(seg(t, .15 * i, .15 * i + .4))
        if k > .02: g.d.text((x, g.Y(.42) + (1 - k) * 40), str(txt), font=F('Black', sz * sc), fill=C(col), anchor='lm')
        x += (ws[i] + gap) * sc
    g.text(.5, .78, P.get('note', ''), 'Black', 52, P.get('notecolor', 'gold'), alpha=ease(seg(t, 1.0, 1.5)))

def sc_pie(g, P, t, dur):
    sh = P['shares']; hl = P.get('hl'); p = ease(seg(t, .2, 1.4)); cx, cy = g.X(.5), g.Y(.42); r = min(g.sw * .32, g.sh * .36); a = -90.0
    for i, (name, pct, col) in enumerate(sh):
        sw_ = 360 * pct / 100 * p; on = hl is None or hl == i; rr = r + (14 * g.u if hl == i else 0)
        g.d.pieslice((cx - rr, cy - rr, cx + rr, cy + rr), a, a + sw_, fill=C(col) if on else (45, 58, 110), outline=C('navy'), width=5); a += 360 * pct / 100
    g.d.ellipse((cx - r * .5, cy - r * .5, cx + r * .5, cy + r * .5), fill=C('navy2'))
    g.text(.5, .42, P.get('center', ''), 'Black', 44, 'white', maxw=.3)
    if hl is not None and t > .4:
        n, pct, col = sh[hl]; g.text(.5, .84, f'{pct}%  {n}', 'Black', 64, col, alpha=ease(seg(t, .4, .9)))
    elif p > .95:
        g.text(.5, .86, P.get('label', ' / '.join(str(s[1]) for s in sh)), 'Black', 64, 'white')

def sc_line(g, P, t, dur):
    g.text(.5, .07, P.get('title', ''), 'ExtraBold', 34, 'grey'); S = P['series']; n = max(len(s['points']) for s in S)
    mx = max(max(s['points']) for s in S); mn = min(min(s['points']) for s in S); p = ease(seg(t, .2, min(dur * .7, 3.2)))
    x0, y0, x1, y1 = g.X(.1), g.Y(.82), g.X(.96), g.Y(.2)
    g.d.line((x0, y0, x1, y0), fill=C('grey'), width=3); g.d.line((x0, y0, x0, y1), fill=C('grey'), width=3)
    m = max(2, int((n - 1) * p) + 1)
    for s in S:
        pts = [(x0 + (x1 - x0) * i / (n - 1), y0 - (y0 - y1) * (v - mn) / max(1e-9, mx - mn) * .92) for i, v in enumerate(s['points'][:m])]
        if len(pts) > 1: g.d.line(pts, fill=C(s['color']), width=int(8 * g.u), joint='curve')
        if p > .97: g.d.text((x1 - 6, pts[-1][1] - 34 * g.u), s.get('end', ''), font=F('Black', 40 * g.u), fill=C(s['color']), anchor='rm')
    for i, s in enumerate(S):
        if p > .97: g.text(.1 + i * .3, .9, s['label'], 'Black', 32, s['color'], anchor='lm', maxw=.28)

def sc_counter(g, P, t, dur):
    k = ease(seg(t, .2, min(dur * .8, 3.0))); v = P.get('from', 0) + (P['to'] - P.get('from', 0)) * k; dec = P.get('decimals', 0)
    s = f"{P.get('prefix', '')}{v:,.{dec}f}{P.get('suffix', '')}"
    g.text(.5, .22, P.get('label', ''), 'ExtraBold', 46, 'grey'); g.text(.5, .52, s, 'Black', P.get('size', 150), P.get('color', 'gold'), scale=pop(seg(t, .1, 1.0)) * .95)
    g.text(.5, .82, P.get('sub', ''), 'Black', 44, 'white', alpha=ease(seg(t, 1.2, 1.7)))

SCENES = dict(big=sc_big, lines=sc_lines, compare=sc_compare, bars=sc_bars, steps=sc_steps, myth=sc_myth, equation=sc_equation, pie=sc_pie, line=sc_line, counter=sc_counter)

# ------------------------------------------------------------------ mascot "Penny"
_pc = {}
def penny_img(size, mouth, blink, mood):
    key = (size, mouth, blink, mood)
    if key in _pc: return _pc[key]
    S = 4; n = size * S; im = Image.new('RGBA', (n, n), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = n / 2; r = n * .46
    d.ellipse((c - r, c - r, c + r, c + r), fill=(214, 150, 20)); d.ellipse((c - r * .93, c - r * .93, c + r * .93, c + r * .93), fill=(255, 200, 40))
    d.ellipse((c - r * .78, c - r * .78, c + r * .78, c + r * .78), outline=(236, 168, 24), width=int(n * .012))
    d.arc((c - r * .85, c - r * .85, c + r * .85, c + r * .85), 200, 260, fill=(255, 232, 150), width=int(n * .03))
    ex = r * .36; ey = c - r * .12; er = r * .2
    for sx in (-1, 1):
        x = c + sx * ex
        if blink: d.line((x - er, ey, x + er, ey), fill=(30, 30, 50), width=int(n * .02))
        else:
            d.ellipse((x - er, ey - er * 1.15, x + er, ey + er * 1.15), fill='white', outline=(30, 30, 50), width=int(n * .012))
            d.ellipse((x - er * .5, ey - er * .45 + (er * .2 if mood == 'think' else 0), x + er * .5, ey + er * .55 + (er * .2 if mood == 'think' else 0)), fill=(25, 25, 45))
        by = ey - er * 1.6
        if mood == 'worried': d.line((x - sx * er * 1.0 * -1 - er, by + (er * .5 if sx > 0 else 0), x + er, by + (0 if sx > 0 else er * .5)), fill=(120, 80, 10), width=int(n * .02))
        elif mood == 'wow': d.arc((x - er, by - er * .6, x + er, by + er * .8), 200, 340, fill=(120, 80, 10), width=int(n * .02))
        else: d.line((x - er, by, x + er, by - (er * .25 if mood == 'happy' else 0)), fill=(120, 80, 10), width=int(n * .02))
    my = c + r * .38; mw = r * .42
    if mouth <= 0:
        if mood == 'worried': d.arc((c - mw * .7, my, c + mw * .7, my + r * .25), 200, 340, fill=(90, 40, 10), width=int(n * .025))
        else: d.arc((c - mw, my - r * .22, c + mw, my + r * .22), 20, 160, fill=(90, 40, 10), width=int(n * .028))
    else:
        h = r * (.08 + .2 * mouth / 5); d.ellipse((c - mw * (.6 + .08 * mouth), my - h * .4, c + mw * (.6 + .08 * mouth), my + h), fill=(90, 30, 20))
        d.ellipse((c - mw * .35, my + h * .3, c + mw * .35, my + h * .95), fill=(220, 90, 100))
    for sx in (-1, 1): d.ellipse((c + sx * r * .6 - r * .1, my - r * .12 - r * .05, c + sx * r * .6 + r * .1, my - r * .12 + r * .08), fill=(255, 150, 120, 140))
    out = im.resize((size, size), Image.LANCZOS); _pc[key] = out; return out

# ------------------------------------------------------------------ captions
NUMW = set('one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion percent dollars dollar cents penny double doubles doubled never always myth truth'.split())
def chunks(s, maxw=3):
    words = s['say'].split(); out, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= maxw or re.search(r'[,.?!:;]$', w): out.append(cur); cur = []
    if cur:
        if out and len(cur) == 1 and len(out[-1]) < maxw: out[-1] += cur
        else: out.append(cur)
    dur = s['end'] - s['start']; wts = [sum(len(w) + 2 for w in c) for c in out]; tot = sum(wts); res = []; t = s['start']
    for c, w in zip(out, wts): dd = dur * w / tot; res.append((t, t + dd, c)); t += dd
    return res

def key_idx(c, hl):
    cl = [re.sub(r"[^\w$%-]", '', w).lower() for w in c]
    for i, w in enumerate(cl):
        if w in hl: return i
    for i, w in enumerate(cl):
        if re.search(r'\d|\$|%', w) or w.split('-')[0] in NUMW: return i
    return max(range(len(c)), key=lambda i: len(cl[i]))

# ------------------------------------------------------------------ render
FMT = dict(short=dict(W=720, H=1280, FPS=30, stage=(0, 120, 720, 720), cap_y=930, cap=74, penny=(360, 1105, 190), logo_y=70),
           long=dict(W=1280, H=720, FPS=24, stage=(30, 60, 1000, 470), cap_y=640, cap=62, penny=(1135, 330, 230), logo_y=32))

def build(script_path, out_dir):
    script = json.loads(Path(script_path).read_text()); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fmt = FMT[script.get('format', 'short')]; W, H, FPS = fmt['W'], fmt['H'], fmt['FPS']
    sents, total, voice = synth(script, out)
    wavfile.write(out / 'mix.wav', SR, (music(len(voice), voice) * 32767).astype(np.int16))
    hop = SR // FPS; nfr = int(total * FPS); env = np.array([np.sqrt(np.mean(voice[i * hop:(i + 1) * hop] ** 2)) if (i + 1) * hop <= len(voice) else 0 for i in range(nfr + 2)])
    ref = np.percentile(env[env > 0.01], 85) if (env > .01).any() else 1; env = np.clip(env / ref, 0, 1)
    bgc = np.zeros((H, W, 3), np.uint8); f = np.linspace(0, 1, H)[:, None]
    for i in range(3): bgc[:, :, i] = (C('navy')[i] * (1 - f) + C('navy2')[i] * f * .8 + C('navy')[i] * f * .2)
    BG = Image.fromarray(bgc)
    caps = [c for s in sents for c in chunks(s)]; hl = set(script.get('highlight', []))
    pcx, pcy, psz = fmt['penny']; logo = script.get('brand', 'PROFIT PERCENT')

    def frame(t):
        img = BG.copy(); g = G(img, fmt); d = g.d
        d.text((W // 2, fmt['logo_y']), logo, font=F('ExtraBold', 26 if W < 800 else 22), fill=C('grey'), anchor='mm')
        cur = None
        for i, s in enumerate(sents):
            nxt = sents[i + 1]['start'] - .08 if i + 1 < len(sents) else 1e9
            if s['start'] - .08 <= t < nxt: cur = (i, s); break
        if cur is None and t >= sents[-1]['start'] - .08: cur = (len(sents) - 1, sents[-1])
        mood = 'happy'
        if cur:
            i, s = cur; mood = s.get('mood', 'happy'); sc = s['scene']; SCENES[sc['type']](g, sc, max(0, t - (s['start'] - .08)), (s['end'] - s['start']))
        for a, b, c in caps:
            if a - .02 <= t < b + .1:
                ws = [w.upper() for w in c]; size = fmt['cap']
                while True:
                    ft = F('Black', size); sp = ft.getlength(' '); wl = [ft.getlength(w) for w in ws]; tot = sum(wl) + sp * (len(ws) - 1)
                    if tot <= W * .94 or size <= 38: break
                    size -= 4
                x = (W - tot) / 2; ki = key_idx(c, hl)
                for j, w in enumerate(ws):
                    d.text((x, fmt['cap_y']), w, font=ft, fill=C('gold') if j == ki else C('white'), anchor='lm', stroke_width=7, stroke_fill=(0, 0, 0)); x += wl[j] + sp
                break
        fi = min(int(t * FPS), len(env) - 1); e = env[fi]; lvl = int(round(clamp(e * 1.15) * 5)); lvl = lvl if t < total - .6 else 0
        blink = (t % 3.4) < .13; bob = math.sin(t * 5) * 5 * (e if e > .1 else .25)
        pim = penny_img(psz, lvl, blink, mood); img.paste(pim, (int(pcx - psz / 2), int(pcy - psz / 2 + bob)), pim)
        d.rectangle((0, H - 8, int(W * t / total), H), fill=C('gold'))
        return img

    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', str(out / 'mix.wav'),
                          '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k', '-shortest', '-movflags', '+faststart', str(out / 'video.mp4')], stdin=subprocess.PIPE)
    for i in range(nfr): p.stdin.write(frame(i / FPS).tobytes())
    p.stdin.close(); p.wait()
    meta = dict(title=script['title'], description=script['description'], tags=script.get('tags', []), format=script.get('format', 'short'), duration=round(total, 1), id=Path(script_path).stem)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1)); print('built', out / 'video.mp4', round(total, 1), 's')

if __name__ == '__main__':
    if sys.argv[1] == 'build': build(sys.argv[2], sys.argv[3])

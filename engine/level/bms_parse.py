"""BMS / BME / BML file -> chart dict (the "events/v1" form the level features read).

- #RANDOM: branch 1 is always taken. Hidden (3x/4x) and mine (Dx/Ex) channels are ignored.
- Long notes: 5x/6x pairs and #LNOBJ.
- Lanes: 1P keys 0..6, scratch 7; 2P keys 8..14, scratch 15. A chart is DP if it has any 2P note.
- Timing follows beatoraja's parser (jbms-parser Section.getTimeLine), so note times match it to the microsecond."""
import re
from collections import defaultdict
from fractions import Fraction

KEY = {'1': 0, '2': 1, '3': 2, '4': 3, '5': 4, '8': 5, '9': 6, '6': 7}  # channel 2nd digit -> lane


def _read(path):
    raw = open(path, 'rb').read()
    for enc in ('shift_jis', 'cp932', 'utf-8', 'euc-kr'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode('latin-1')


def _lines(text):
    out, stack, rnd = [], [], 1
    for ln in text.splitlines():
        s = ln.strip(); u = s.upper()
        if u.startswith('#RANDOM') or u.startswith('#SETRANDOM') or u.startswith('#ENDRANDOM'):
            continue
        if u.startswith('#IF'):
            stack.append(u[3:].strip() != str(rnd)); continue
        if u.startswith('#ELSEIF'):
            stack and stack.__setitem__(-1, u[7:].strip() != str(rnd)); continue
        if u.startswith('#ELSE'):
            stack and stack.__setitem__(-1, not stack[-1]); continue
        if u.startswith('#ENDIF') or u.startswith('#END IF'):
            stack and stack.pop(); continue
        if not any(stack) and s.startswith('#'):
            out.append(s)
    return out


def parse_canonical(path):
    hdr, bpms, stops, mlen, data = {}, {}, {}, defaultdict(lambda: Fraction(1)), []
    for s in _lines(_read(path)):
        m = re.match(r'#(\d{3})([0-9A-Za-z]{2}):(.*)', s)
        if m:
            bar, ch, v = int(m[1]), m[2].upper(), m[3].strip()
            if ch == '02':
                try:
                    mlen[bar] = Fraction(v)
                except (ValueError, ZeroDivisionError):
                    pass
            else:
                data.append((bar, ch, re.sub(r'\s', '', v)))
            continue
        m = re.match(r'#(BPM|EXBPM)([0-9A-Za-z]{2})\s+(\S+)', s, re.I)
        if m:
            bpms[m[2]] = float(m[3]); continue
        m = re.match(r'#STOP([0-9A-Za-z]{2})\s+(\S+)', s, re.I)
        if m:
            stops[m[1]] = float(m[2]); continue
        m = re.match(r'#(\w+)\s*(.*)', s)
        if m:
            hdr[m[1].upper()] = m[2].strip()
    b62 = hdr.get('BASE', '').strip() == '62'  # #BASE 62: case-sensitive object ids
    U = (lambda x: x) if b62 else str.upper
    bpms = {U(k): v for k, v in bpms.items()}; stops = {U(k): v for k, v in stops.items()}
    lnobj = U(hdr.get('LNOBJ', ''))
    bar_start, pos = {}, Fraction(0)
    for b in range(max([d[0] for d in data] + [0]) + 2):
        bar_start[b] = pos; pos += mlen[b] * 4
    raw, bpm_ev, stop_ev = [], {}, {}
    for bar, ch, v in data:
        objs = [v[i:i + 2] for i in range(0, len(v) - len(v) % 2, 2)]
        for i, o in enumerate(objs):
            if o == '00':
                continue
            beat = bar_start[bar] + mlen[bar] * 4 * Fraction(i, len(objs))
            ou = U(o)
            if ch == '03':
                try:
                    bpm_ev[beat] = float(int(o, 16))
                except ValueError:
                    pass
            elif ch == '08' and ou in bpms:
                bpm_ev[beat] = bpms[ou]
            elif ch == '09' and ou in stops:
                stop_ev[beat] = stop_ev.get(beat, 0) + stops[ou]
            elif ch[0] in '12' and ch[1] in KEY:
                raw.append((beat, KEY[ch[1]] + 8 * (ch[0] == '2'), ou, 'n'))
            elif ch[0] in '56' and ch[1] in KEY:
                raw.append((beat, KEY[ch[1]] + 8 * (ch[0] == '6'), ou, 'l'))
    bpm0 = float(hdr.get('BPM', 130) or 130)
    # jbms-parser Section.getTimeLine replica (matches beatoraja to the microsecond): timelines are created
    # per bar in order (bar line, then bpm/stop events by position, then channel lines in file order); each new timeline's
    # time = lower existing timeline's time + its stop + 2.4e8 * d(section) / its bpm (double), emitted as (long).
    TLCH = {'01', '04', '07'} | {a + c for a in '123456DE' for c in '123456789'}
    nbar = len(bar_start)
    secd, acc = [], 0.0
    for bb in range(nbar):
        secd.append(acc); acc += float(mlen[bb])
    bylines = defaultdict(list)
    for bar, ch, v in data:
        bylines[bar].append((ch, v))
    keys, tl = [0.0], {0.0: [0.0, bpm0, 0]}  # key -> [time_us (double), bpm, stop_us (long)]
    import bisect

    def get(k):
        if k in tl:
            return tl[k]
        j = bisect.bisect_left(keys, k) - 1
        t0, bp, st = tl[keys[j]]
        e = [t0 + st + 2.4e8 * (k - keys[j]) / bp, bp, 0]
        keys.insert(j + 1, k); tl[k] = e
        return e
    keyof = {}
    for bar in range(nbar):
        sn, rate = secd[bar], float(mlen[bar])
        get(sn); keyof.setdefault(bar_start[bar], sn)
        evs = []
        for ch, v in bylines.get(bar, ()):
            n = len(v) // 2
            for i in range(n):
                o = v[2 * i:2 * i + 2]
                if o == '00':
                    continue
                beat = bar_start[bar] + mlen[bar] * 4 * Fraction(i, n)
                k = sn + (i / n) * rate
                if (ch == '03' and beat in bpm_ev) or (ch == '08' and beat in bpm_ev):
                    evs.append((k, 0, bpm_ev[beat], beat))
                elif ch == '09' and beat in stop_ev:
                    evs.append((k, 1, stop_ev[beat], beat))
        for k, typ, x, beat in sorted(evs):
            e = get(k); keyof.setdefault(beat, k)
            if typ == 0:
                e[1] = x
            else:
                e[2] = int(2.4e8 * (x / 192.0) / e[1])
        for ch, v in bylines.get(bar, ()):
            if ch not in TLCH:
                continue
            n = len(v) // 2
            for i in range(n):
                if v[2 * i:2 * i + 2] != '00':
                    k = sn + (i / n) * rate
                    get(k); keyof.setdefault(bar_start[bar] + mlen[bar] * 4 * Fraction(i, n), k)

    def us_of(beat):
        return int(tl[keyof[beat]][0])

    def beat_of(beat):
        return keyof[beat] * 4

    notes, lnopen, last_tap = [], {}, {}
    for beat, lane, o, typ in sorted(raw, key=lambda r: (r[0], r[1])):
        if typ == 'l':
            if lane in lnopen:
                notes.append(('hold', lnopen.pop(lane), lane, beat))
            else:
                lnopen[lane] = beat
        elif lnobj and o == lnobj:
            if lane in last_tap:
                k = last_tap.pop(lane)
                notes[k] = ('hold', notes[k][1], lane, beat)
        else:
            last_tap[lane] = len(notes); notes.append(('tap', beat, lane, None))
    dp = any(n[2] >= 8 for n in notes)
    lnt, rel = {'1': ('LN', False), '2': ('CN', True), '3': ('HCN', True)}.get(hdr.get('LNMODE', '').strip(), ('undefined', False))
    out = []
    for kind, b, lane, eb in notes:
        out.append(dict(beat=beat_of(b), control='scratch' if lane % 8 == 7 else 'key', end_beat=None if eb is None else beat_of(eb),
                        end_us=None if eb is None else us_of(eb), kind=kind, lane=lane,
                        ln_type=lnt if kind == 'hold' else None, release_required=rel if kind == 'hold' else None,
                        side=int(lane >= 8), time_us=us_of(b)))
    out.sort(key=lambda n: (n['time_us'], n['lane']))
    timing, pb = [], None  # exporter: emit bpm transitions and every stop
    for k in keys:
        t, bp, st = tl[k]
        if pb is None or bp != pb or st != 0:
            timing.append(dict(beat=k * 4, bpm=bp, scroll=1.0, stop_us=st, time_us=int(t)))
        pb = bp
    dur = max([(n['end_us'] or n['time_us']) for n in out] + [0])

    def num(k):
        try:
            return float(hdr[k])
        except (KeyError, ValueError):
            return None
    md = dict(title=hdr.get('TITLE'), artist=hdr.get('ARTIST'), playlevel=hdr.get('PLAYLEVEL'), total=num('TOTAL') if num('TOTAL') is not None else 100.0,  # jbms-parser default
              judgerank=num('RANK'), hold_count=sum(n['kind'] == 'hold' for n in out),
              tap_count=sum(n['kind'] == 'tap' for n in out), path=str(path))
    return dict(mode='DP' if dp else 'SP', notes=out, timing=timing, duration_us=dur, metadata=md, ln_interpretation=0,
                undefined_ln=lnt == 'undefined' and any(n['kind'] == 'hold' for n in out), schema_version='events/v1')

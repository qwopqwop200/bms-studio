"""Stair, chord-stream, jack, scratch and beat-grid rhythm statistics of a chart (feats() takes the chart dict)."""
import math
from collections import Counter, defaultdict
import numpy as np
GRID_TOL = 0.015


def runs_mono(rows, ioi_tol=1.3, min_len=4, steps=(1,)):
    """rows: list of (t, beat, centre) for one side. Count heads in maximal runs where centre moves by +-1 (same sign)
    between consecutive rows with near-constant IOI; returns (#rows in runs, #runs, longest)."""
    inrun = 0; nruns = 0; longest = 0
    i = 0; n = len(rows)
    while i < n - 1:
        j = i; d0 = None; g0 = None
        while j + 1 < n:
            d = rows[j + 1][2] - rows[j][2]; g = rows[j + 1][0] - rows[j][0]
            if not any(abs(abs(d) - st) < 1e-6 for st in steps) or g <= 0 or g > 300000: break
            if d0 is None: d0, g0 = d, g
            elif d != d0 or max(g, g0) > ioi_tol * min(g, g0): break
            j += 1
        L = j - i + 1
        if L >= min_len: inrun += L; nruns += 1; longest = max(longest, L)
        i = j if j > i else i + 1
    return inrun, nruns, longest

def path_stairs(ts, byt, step, min_len=4, ioi_tol=1.3, max_gap=300000):
    """Stairs through chord rows ('ゴミ付き階段'): DP over consecutive rows; a note at lane l continues a path
    ending at lane l-step (direction +) or l+step (direction -) in the previous row, with regular IOI.
    Returns number of rows covered by paths of length >= min_len and the longest path."""
    prev = {}  # (lane, dir) -> length
    covered = set(); longest = 0; start_idx = {}
    for i, t in enumerate(ts):
        cur = {}; cur_start = {}
        ok_gap = i > 0 and 0 < t - ts[i - 1] <= max_gap
        reg = ok_gap and (i < 2 or max(t - ts[i - 1], ts[i - 1] - ts[i - 2]) <= ioi_tol * min(t - ts[i - 1], ts[i - 1] - ts[i - 2]))
        for l in byt[t]:
            for d in (1, -1):
                L = 1; st = i
                if ok_gap and (l - d * step, d) in prev:
                    pl = prev[(l - d * step, d)]
                    if pl == 1 or reg: L = pl + 1; st = start_idx[(l - d * step, d)]
                cur[(l, d)] = L; cur_start[(l, d)] = st
                if L >= min_len:
                    covered.update(range(st, i + 1)); longest = max(longest, L)
        prev, start_idx = cur, cur_start
    return len(covered), longest

def feats(c):
    """chart dict -> new note-level metrics."""
    notes = [n for n in c['notes'] if n.get('kind') in ('tap', 'hold') and n.get('control') in ('key', 'scratch')]
    dur = max(c.get('duration_us') or 0, max((n['time_us'] for n in notes), default=0) + 1) / 1e6
    f = Counter()
    sides = (0, 1) if c.get('mode') == 'DP' else (0,)
    keyheads = 0
    rows_sizes = []; shapes = Counter(); chord_beats = []
    beats_all = []
    for s in sides:
        base = 8 * s
        keys = [n for n in notes if n['control'] == 'key' and n['side'] == s]
        scr = sorted(n['time_us'] for n in notes if n['control'] == 'scratch' and n['side'] == s)
        keyheads += len(keys)
        byt = defaultdict(set); beat_of = {}
        for n in keys:
            byt[n['time_us']].add(n['lane'] - base); beat_of[n['time_us']] = n.get('beat')
        ts = sorted(byt)
        # ---- stairs: singleton rows, and centroid of 1-2 key rows (double stairs)
        single = [(t, beat_of[t], next(iter(byt[t]))) for t in ts if len(byt[t]) == 1]
        a, b, l = runs_mono(single); f['st_single_rows'] += a; f['st_single_runs'] += b; f['st_single_longest'] = max(f['st_single_longest'], l)
        a, b, l = runs_mono(single, ioi_tol=1.05, min_len=5); f['st_single5_rows'] += a
        # all rows sequence but chords break: allow only rows of size<=2 with adjacent lanes moving together
        dbl = [(t, beat_of[t], sum(byt[t]) / len(byt[t])) for t in ts if len(byt[t]) == 2 and max(byt[t]) - min(byt[t]) <= 2]
        a, b, l = runs_mono(dbl); f['st_double_rows'] += a
        # mixed: any row size<=2, centre = mean lane; steps of exactly 1
        mix = [(t, beat_of[t], sum(byt[t]) / len(byt[t])) for t in ts if len(byt[t]) <= 2]
        a, b, l = runs_mono(mix); f['st_mix_rows'] += a
        a, b, l = runs_mono(single, steps=(2,)); f['st_step2_rows'] += a
        a, b, l = runs_mono(single, steps=(1, 2)); f['st_step12_rows'] += a
        a, b, l = runs_mono(mix, steps=(1, 2)); f['st_mix12_rows'] += a
        a, b, l = runs_mono(single, steps=(1, 2), min_len=3, ioi_tol=1.05); f['st_step12_len3_rows'] += a
        a, l = path_stairs(ts, byt, 1); f['st_path1_rows'] += a; f['st_path1_longest'] = max(f['st_path1_longest'], l)
        a, l = path_stairs(ts, byt, 2); f['st_path2_rows'] += a
        a, l = path_stairs(ts, byt, 1, min_len=5); f['st_path1_5_rows'] += a
        f['key_rows'] += len(ts)
        # ---- chords
        for t in ts:
            k = len(byt[t]); rows_sizes.append(k)
            if k >= 2:
                shapes[(s, tuple(sorted(byt[t])))] += 1
                if beat_of[t] is not None: chord_beats.append(beat_of[t])
        # chord streams: consecutive chord rows (>=2 keys) >=4 in a row with gaps <=300 ms
        streak = 0
        for i, t in enumerate(ts):
            if len(byt[t]) >= 2 and (i == 0 or t - ts[i - 1] <= 300000): streak += 1
            else:
                if streak >= 4: f['ch_stream_rows'] += streak
                streak = 1 if len(byt[t]) >= 2 else 0
        if streak >= 4: f['ch_stream_rows'] += streak
        # ---- jacks: same-lane intervals in beats and ms
        lanes = defaultdict(list)
        for n in keys: lanes[n['lane']].append((n['time_us'], n.get('beat')))
        for ln, ev in lanes.items():
            ev.sort(); run = 1
            for (t0, b0), (t1, b1) in zip(ev, ev[1:]):
                ms = (t1 - t0) / 1000
                for thr in (100, 125, 150, 175): f[f'jk_le{thr}'] += ms <= thr
                if b0 is not None and b1 is not None and b1 > b0:
                    bb = b1 - b0
                    f['jk_le_1_4b'] += bb <= 0.25 + 1e-6
                    f['jk_le_1_3b'] += bb <= 1 / 3 + 1e-6
                    f['jk_le_1_2b'] += bb <= 0.5 + 1e-6
                    f['jk_same_lane_ioi'] += 1
                    if bb <= 0.25 + 1e-6 and ms <= 200: run += 1
                    else:
                        if run >= 3: f['jk_run3_heads'] += run
                        if run == 2: f['jk_pair'] += 1
                        run = 1
            if run >= 3: f['jk_run3_heads'] += run
            elif run == 2: f['jk_pair'] += 1
        # ---- scratch within key streams / with chords / BSS
        kt = np.array(ts, dtype=np.int64)
        for t in scr:
            j = np.searchsorted(kt, t)
            before = j > 0 and t - kt[j - 1] <= 250000; after = j < len(kt) and kt[j] - t <= 250000
            f['sc_in_stream'] += before and after
            if j < len(kt) and kt[j] == t: f['sc_with_keys'] += 1
            if j < len(kt) and kt[j] == t and len(byt[kt[j]]) >= 2: f['sc_with_chord'] += 1
        f['sc_heads'] += len(scr)
        f['sc_bss'] += sum(1 for n in notes if n['control'] == 'scratch' and n['side'] == s and n['kind'] == 'hold')
        sr = np.array(scr)
        if len(sr) > 1:
            g = np.diff(sr) / 1000; f['sc_fast_pairs'] += int((g <= 200).sum()); f['sc_le300'] += int((g <= 300).sum())
    # ---- rhythm on beat grid (all key+scratch rows, BPM normalised by beat coordinate)
    rb = sorted({n['beat'] for n in notes if n.get('beat') is not None})
    def on(b, den): x = (b * den) % 1; return min(x, 1 - x) * 1 < GRID_TOL * den
    if len(rb) > 10:
        rb = np.array(rb)
        g16 = np.array([on(b, 4) for b in rb]); g8 = np.array([on(b, 2) for b in rb]); g4 = np.array([on(b, 1) for b in rb])
        trip = np.array([on(b, 3) or on(b, 6) for b in rb]) & ~g16
        f['rh_off16'] = 1 - g16.mean(); f['rh_trip'] = trip.mean(); f['rh_odd16'] = (g16 & ~g8).mean()
        f['rh_offbeat8'] = (g8 & ~g4).mean()
        g32 = np.array([on(b, 8) for b in rb]); g64 = np.array([on(b, 16) for b in rb])
        f['rh_on32_not16'] = (g32 & ~g16).mean(); f['rh_on64_not32'] = (g64 & ~g32).mean()
        f['rh_off_fine'] = (~g64 & ~trip).mean()
        dist = np.array([min(min((b * 4) % 1, 1 - (b * 4) % 1) / 4, min((b * 3) % 1, 1 - (b * 3) % 1) / 3) for b in rb])
        f['rh_delay'] = float(((dist > 0.004) & (dist < 0.03)).mean())
        f['rh_delay_rows'] = float(((dist > 0.004) & (dist < 0.03)).sum())
        # syncopation: rows on odd 16th whose neighbouring 8th positions (b +- 1/4) are empty
        bs = set(np.round(rb * 48).astype(int))
        odd = [b for b, a1, a2 in zip(rb, g16, g8) if a1 and not a2]
        f['rh_sync16'] = sum(1 for b in odd if round((b - .25) * 48) not in bs and round((b + .25) * 48) not in bs) / len(rb)
        ioi = np.diff(rb); ioi = ioi[(ioi > 0) & (ioi <= 2)]
        if len(ioi) > 5:
            tok = Counter(np.round(ioi * 48).astype(int)); p = np.array(list(tok.values())) / len(ioi)
            f['rh_ioi_entropy'] = float(-(p * np.log2(p)).sum())
            f['rh_ioi_change'] = float(np.mean(np.abs(np.diff(ioi)) > 0.02))
            q = np.round(ioi * 48).astype(int); f['rh_ioi_distinct'] = len(set(q))
            # fraction of IOIs that are not 1/4,1/2,1 beat
            f['rh_ioi_irregular'] = float(np.mean(~np.isin(q, [12, 24, 48, 6])))
    sizes = np.array(rows_sizes) if rows_sizes else np.zeros(1)
    out = {k: float(v) for k, v in f.items()}
    nk = max(keyheads, 1); nrows = max(len(rows_sizes), 1)
    out.update(keyheads=keyheads, dur=dur, ch_ge3_ratio=float((sizes >= 3).mean()), ch_ge2_ratio=float((sizes >= 2).mean()),
               ch_shape_n=len(shapes), ch_shape_entropy=float(-sum(v / sum(shapes.values()) * math.log2(v / sum(shapes.values())) for v in shapes.values())) if shapes else 0.,
               ch_rows_per_beat=len(chord_beats) / max((max(chord_beats) - min(chord_beats)) if len(chord_beats) > 1 else 1, 1))
    for k in [k for k in out if k.startswith(('st_', 'jk_', 'ch_stream'))]: out[k + '/kh'] = out[k] / nk
    out['st_path1_rows/rows'] = out.get('st_path1_rows', 0.) / max(out.get('key_rows', 0.), 1)
    out['st_path2_rows/rows'] = out.get('st_path2_rows', 0.) / max(out.get('key_rows', 0.), 1)
    out['jk_le_1_2b/ioi'] = out.get('jk_le_1_2b', 0.) / max(out.get('jk_same_lane_ioi', 0.), 1)
    for k in ('sc_in_stream', 'sc_with_keys', 'sc_with_chord', 'sc_bss', 'sc_fast_pairs', 'sc_le300'):
        out[k + '/heads'] = out.get(k, 0.) / max(keyheads + out.get('sc_heads', 0), 1)
        out[k + '/min'] = out.get(k, 0.) / dur * 60
    out['sc_heads/min'] = out.get('sc_heads', 0.) / dur * 60
    return out


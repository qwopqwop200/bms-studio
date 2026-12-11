"""Tempo map from the beat head: beat probabilities (25 Hz, frame k centred at k * 0.04 + 0.02 s) -> main BPM, offset,
piecewise-constant BPM changes and a time -> chart-beat function for the BMS writer."""
import numpy as np


def peaks(p, thr=.5, w=2, sub=True):
    """beat times (s) = local maxima above thr within +-w frames; sub: parabolic sub-frame position (removes the fixed
    up-to-20 ms phase bias at tempos commensurate with the 40 ms frame, e.g. 150 BPM = 10 frames)"""
    out = []
    for k in range(len(p)):
        if p[k] >= thr and p[k] == p[max(0, k - w):k + w + 1].max() and (k == 0 or p[k] > p[max(0, k - w):k].max()):  # plateau: first frame only
            o = 0.
            if sub and 0 < k < len(p) - 1:
                den = p[k - 1] - 2 * p[k] + p[k + 1]
                if den < 0:
                    o = float(np.clip(.5 * (p[k - 1] - p[k + 1]) / den, -.5, .5))
            out.append((k + o) * .04 + .02)
    return np.array(out)


def index_beats(b, win=8):
    """integer beat index per detected beat; a gap of ~n local IBIs counts as n - 1 missed beats"""
    d = np.diff(b); idx = [0]
    for j in range(len(d)):
        ref = np.median(d[max(0, j - win):j + win + 1])
        idx.append(idx[-1] + max(1, int(round(d[j] / ref))))
    return np.array(idx, float)


def segment(b, idx, pen=20., minlen=3):
    """optimal piecewise-linear fit of beat time vs beat index; cost = residual^2 in (10 ms)^2 units + pen per segment"""
    n = len(b); INF = 1e18
    def cost(i, j):
        x, y = idx[i:j], b[i:j]
        A = np.vstack([x, np.ones_like(x)]).T
        r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        return float((r ** 2).sum()) / 1e-4
    best = np.full(n + 1, INF); best[0] = -pen; arg = np.zeros(n + 1, int)
    for j in range(minlen, n + 1):
        for i in range(0, j - minlen + 1):
            if best[i] >= INF or (i and i < minlen):
                continue
            v = best[i] + pen + cost(i, j)
            if v < best[j]:
                best[j], arg[j] = v, i
    cuts = [n]
    while cuts[-1] > 0:
        cuts.append(arg[cuts[-1]])
    return cuts[::-1]


def _note_phase(t_notes, lo, hi, x0, t0, p, max_ms=25., tol=.010):
    """shift (s) of a segment's beat line maximising notes within tol of a 1/4 or 1/6 beat line"""
    tt = t_notes[(t_notes >= lo) & (t_notes < hi)]
    if len(tt) < 8:
        return 0.
    best = (-1, 0.)
    for d in np.arange(-max_ms, max_ms + .5, 1.) / 1000.:
        x = x0 + (tt - (t0 + d)) / p
        ok = np.zeros(len(tt), bool)
        for sub in (4, 6):
            f = x * sub
            ok |= np.abs(f - np.round(f)) / sub * p < tol
        if ok.sum() > best[0] or (ok.sum() == best[0] and abs(d) < abs(best[1])):
            best = (int(ok.sum()), float(d))
    return best[1]


def bms_tempo(beat_probs=None, beats=None, notes_t=None, pen=20., minlen=3, merge=.015, drift_ms=3., event_grid=48, jump_ms=40., blip_ms=20.):
    """Tempo for the BMS writer: -> (bpm0, offset_s, changes=[(t_s, bpm)], beat_fn).
    - segments: beat time = a + period * beat_index (optimal piecewise fit), neighbours within `merge` merged;
    - BPM: the coarsest of integer / 0.1 / 0.01 / 0.001 whose drift over the segment stays < drift_ms;
    - phase: robust median; if notes_t (audio times of the chart's notes) is given, each segment's line is shifted by
      <= 25 ms to put the most notes on 1/4 or 1/6 beat lines;
    - a change sits at the 1/event_grid position of the previous grid nearest to the new segment's line
      (scroll_map.EVENT_GRID uses the same value so build_map keeps it);
    - phase jumps: same-BPM neighbours merge only if their phase is continuous (< jump_ms); when no change position
      reaches the new phase within blip_ms (a STOP, or a short tempo change the segmentation absorbed), one blip beat
      (old grid's last beat -> the new line's next beat) carries it.
    beat_fn(t) -> chart beat of audio time t under the returned map."""
    b = peaks(beat_probs) if beats is None else np.sort(np.asarray(beats, float))
    if len(b) < 6:
        bpm = 60. / np.median(np.diff(b)) if len(b) > 1 else 150.
        off = float(b[0]) if len(b) else 0.
        return bpm, off, [], (lambda t: (np.asarray(t) - off) * bpm / 60.)
    idx = index_beats(b); cuts = segment(b, idx, pen, minlen)
    groups = []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        p, a = np.polyfit(idx[s0:s1], b[s0:s1], 1)
        jump = 0.
        if groups:   # phase jump between the old group's line and this segment at its first beat (mod one beat): a STOP or a
            g0 = groups[-1][0]; pg, ag = np.polyfit(idx[g0:s0], b[g0:s0], 1)   # short tempo change the segmentation absorbed
            d = (a + p * idx[s0]) - (ag + pg * idx[s0]); jump = abs(((d / p) + .5) % 1. - .5) * p * 1000
        if groups and abs(groups[-1][2] / p - 1) < merge and jump < jump_ms:
            g0 = groups[-1][0]; groups[-1] = (g0, s1, np.polyfit(idx[g0:s1], b[g0:s1], 1)[0])
        else:
            groups.append((s0, s1, p))
    lines = []                                    # (own line intercept a, period p, first beat index, first beat time)
    for s0, s1, p in groups:
        span = idx[s1 - 1] - idx[s0]; bpm = 60. / p
        for cand in (round(bpm), round(bpm * 10) / 10, round(bpm * 100) / 100, round(bpm * 1000) / 1000):
            if abs(60. / cand - p) * span * 1000 < drift_ms:
                bpm = float(cand); break
        else:
            bpm = round(bpm, 3)   # BMS BPMs with > 3 decimals are rare; the writer prints the value exactly anyway
        p = 60. / bpm
        lines.append((float(np.median(b[s0:s1] - p * idx[s0:s1])), p, idx[s0], b[s0], b[s0 - 1] if s0 else b[s0]))
    nt = None if notes_t is None else np.sort(np.asarray(notes_t, float))
    segs = []                                     # (chart beat x0, audio time t0, period)
    for k, (a, p, i0, tb, tprev) in enumerate(lines):
        if nt is not None:
            lo = -1e9 if k == 0 else tb - p / 2
            hi = lines[k + 1][3] - lines[k + 1][1] / 2 if k + 1 < len(lines) else 1e9
            a += _note_phase(nt, lo, hi, 0., a, p)
        if not segs:
            segs.append((0., a, p)); continue
        x0, t0, pq = segs[-1]
        own = a + p * i0                          # the new segment's first own beat
        best = None                               # change between the last old beat and the first new one, where the new
        for j in range(int(np.floor((tprev - .25 * pq - t0) / pq * event_grid)),      # line's beat phase matches the chart's
                       int(np.ceil((own + .25 * p - t0) / pq * event_grid)) + 1):
            x = x0 + j / event_grid
            tc = t0 + (x - x0) * pq
            if tc <= t0:
                continue
            mis = abs(((x - (tc - a) / p) + .5) % 1. - .5) * p * 1000      # ms
            cost = mis + 1e-3 * abs(tc - tprev) * 1000
            if best is None or cost < best[0]:
                best = (cost, x, tc)
        if best[0] - 1e-3 * abs(best[2] - tprev) * 1000 > blip_ms:
            # the new line's phase is unreachable by a change on the old grid (same BPM after a STOP, or a short tempo
            # change): one blip beat from the last old beat to the next new-line beat, then the new BPM -> exact phase
            xb = x0 + np.round((tprev - t0) / pq); tb = t0 + (xb - x0) * pq
            if xb <= x0:
                xb, tb = x0 + 1., t0 + pq
            T = a + p * np.ceil((tb + .5 * p - a) / p - 1e-9)
            segs.append((xb, tb, T - tb)); segs.append((xb + 1., T, p))
            continue
        segs.append((best[1], best[2], p))
    bpm0, off = 60. / segs[0][2], segs[0][1]
    changes = [(t, 60. / p) for _, t, p in segs[1:]]
    ts = np.array([s[1] for s in segs]); xs = np.array([s[0] for s in segs]); ps = np.array([s[2] for s in segs])

    def beat_fn(t):
        t = np.asarray(t, float)
        k = np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(segs) - 1)
        return xs[k] + (t - ts[k]) / ps[k]
    return bpm0, off, changes, beat_fn

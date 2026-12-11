"""Raw density / chord / jack / hand / scratch / hold / tempo statistics of a chart (feats() takes the chart dict)."""
import math
import numpy as np


def qs(x, pre, out, q=(50, 75, 90, 95, 99, 100)):
    if len(x) == 0:
        for k in q:
            out[f'{pre}_p{k}'] = np.nan
        return
    v = np.percentile(x, q)
    for k, a in zip(q, v):
        out[f'{pre}_p{k}'] = float(a)


def window_counts(t, W):
    """number of notes in [t_i - W, t_i] for each note i (t sorted, seconds)."""
    j = np.searchsorted(t, t - W, side='left')
    return (np.arange(len(t)) - j + 1).astype(float)


def strain(t, lanes, nl, dec_ind=0.125, dec_all=0.3, hold_end=None):
    """osu!mania-like strain (simplified): individual per-lane + overall, evaluated at note times."""
    n = len(t)
    ind = np.zeros(nl)
    last = np.full(nl, -1e9)
    overall = 0.
    lt = -1e9
    S = np.empty(n)
    for i in range(n):
        dt = t[i] - lt
        overall = overall * dec_all ** dt + 1.
        L = lanes[i]
        ind[L] = ind[L] * dec_ind ** (t[i] - last[L]) + 2.
        last[L] = t[i]
        lt = t[i]
        S[i] = overall + ind[L]
    return S


def section_peaks(t, S, sec=0.4):
    if len(t) == 0:
        return np.zeros(0)
    b = (t // sec).astype(int)
    out = np.full(b.max() + 1, 0.)
    np.maximum.at(out, b, S)
    return out


def weighted_top(p, w=0.9):
    p = np.sort(p)[::-1]
    return float((p * w ** np.arange(len(p))).sum())


def feats(c):
    """chart dict -> raw feature dict (None if < 10 notes)."""
    notes = [n for n in c['notes'] if n['kind'] in ('tap', 'hold')]
    if len(notes) < 10:
        return None
    dp = c['mode'] == 'DP'
    nl = 16 if dp else 8
    notes.sort(key=lambda n: (n['time_us'], n['lane']))
    t = np.array([n['time_us'] for n in notes], float) / 1e6
    t -= t[0]
    lane = np.array([n['lane'] for n in notes], int)
    hold = np.array([n['kind'] == 'hold' for n in notes])
    end = np.array([(n['end_us'] or n['time_us']) for n in notes], float) / 1e6 - (notes[0]['time_us'] / 1e6)
    scr = (lane % 8) == 7
    md = c['metadata']
    o = {}
    N = len(t)
    dur = max(t[-1], 1.)
    o['n_notes'] = N
    o['dur'] = dur
    o['mean_nps'] = N / dur
    tot = md.get('total')
    o['total_per_note'] = float(tot) / N if tot else np.nan
    o['total'] = float(tot) if tot else np.nan
    o['judgerank'] = float(md['judgerank']) if md.get('judgerank') is not None else np.nan
    # ---- strains
    for da in (0.3, 0.1, 0.03):
        S = strain(t, lane, nl, dec_all=da)
        pk = section_peaks(t, S)
        o[f'strain{da}_top'] = weighted_top(pk)
        qs(pk[pk > 0], f'strain{da}_sec', o, q=(50, 90, 97, 100))
        o[f'strain{da}_pm4'] = float(np.mean(S ** 4) ** .25)
    # ---- sliding densities (evaluated at notes) + power means
    for W in (1., 4., 16., 60.):
        d = window_counts(t, W) / W
        qs(d, f'dens{int(W)}', o, q=(50, 90, 97, 100))
        for pw in (2, 6):
            o[f'dens{int(W)}_pm{pw}'] = float(np.mean(d ** pw) ** (1 / pw))
    # time spent above density thresholds (2 s windows), as fraction of notes
    d2 = window_counts(t, 2.) / 2.
    for th in (8, 12, 16, 20, 25, 30):
        o[f'frac_d2_ge{th}'] = float((d2 >= th).mean())
    # ---- rows / chords
    rows = np.concatenate(([True], np.diff(t) > 0.002))
    rid = np.cumsum(rows) - 1
    rsz = np.bincount(rid).astype(float)
    rt = t[rows]
    o['row_rate'] = len(rsz) / dur
    o['notes_per_row'] = float(rsz.mean())
    for k in (2, 3, 4, 5):
        o[f'row_ge{k}'] = float((rsz >= k).mean())
    rd = window_counts(rt, 2.)
    o['chord_in_burst'] = float(np.average(rsz, weights=rd ** 2))
    ioi = np.diff(rt)
    qs(ioi, 'row_ioi', o, q=(1, 5, 10, 25, 50))
    # ---- jacks (key lanes only)
    jk = []
    for L in range(nl):
        if L % 8 == 7:
            continue
        tl = t[lane == L]
        if len(tl) > 1:
            jk.append(np.diff(tl))
    jk = np.concatenate(jk) if jk else np.zeros(0)
    qs(jk, 'jack', o, q=(1, 5, 10, 25, 50))
    o['jack_lt125'] = float((jk < .125).mean()) if len(jk) else 0.
    o['jack_lt180'] = float((jk < .18).mean()) if len(jk) else 0.
    # ---- hands (per side): left = scratch + key 0..2, right = key 3..6
    hand_pk, hand_mean, side_pk = [], [], []
    for side in ((0, 1) if dp else (0,)):
        base = 8 * side
        on = (lane >= base) & (lane < base + 8)
        k = lane - base
        # scratch hand = scratch + its 3 nearest keys (1P: key1-3, 2P: key5-7); other hand = the 4 remaining keys
        near3 = (k <= 2) if side == 0 else ((k >= 4) & (k <= 6))
        for hn, m in (('L', on & ((k == 7) | near3)), ('R', on & (k <= 6) & ~near3)):
            th = t[m]
            if len(th) > 5:
                dh = window_counts(th, 2.) / 2.
                hand_pk.append(float(np.percentile(dh, 97))); hand_mean.append(len(th) / dur)
            else:
                hand_pk.append(0.); hand_mean.append(0.)
        ts = t[on]
        if len(ts) > 5:
            S = strain(ts, lane[on] - base, 8)
            side_pk.append(weighted_top(section_peaks(ts, S)))
        else:
            side_pk.append(0.)
    o['hand_pk_max'] = max(hand_pk); o['hand_pk_min'] = min(hand_pk)
    o['hand_mean_max'] = max(hand_mean); o['hand_mean_min'] = min(hand_mean)
    o['hand_asym'] = (max(hand_pk) - min(hand_pk)) / (max(hand_pk) + 1e-6)
    if not dp:
        o['hand_L_pk'], o['hand_R_pk'] = hand_pk
    # ---- scratch
    o['scr_frac'] = float(scr.mean())
    o['scr_nps'] = float(scr.sum() / dur)
    if scr.sum() > 3:
        ts = t[scr]
        o['scr_d2_p97'] = float(np.percentile(window_counts(ts, 2.) / 2., 97))
        si = np.diff(ts)
        o['scr_ioi_p10'] = float(np.percentile(si, 10))
        # scratch rows that also contain keys; scratch with left-hand keys within 100 ms (same side)
        rs_scr = np.zeros(len(rsz)); np.add.at(rs_scr, rid, scr)
        o['scr_key_rows'] = float(((rs_scr > 0) & (rsz > rs_scr)).sum() / dur)
        lh = (~scr) & (((lane < 8) & (lane <= 2)) | ((lane >= 8) & (lane >= 12) & (lane <= 14)))
        tl = t[lh]
        if len(tl):
            j = np.searchsorted(tl, ts)
            near = np.minimum(np.abs(ts - tl[np.clip(j, 0, len(tl) - 1)]), np.abs(ts - tl[np.clip(j - 1, 0, len(tl) - 1)]))
            o['scr_lh_near100'] = float((near < .1).mean())
        else:
            o['scr_lh_near100'] = 0.
    else:
        o['scr_d2_p97'] = 0.; o['scr_ioi_p10'] = np.nan; o['scr_key_rows'] = 0.; o['scr_lh_near100'] = 0.
    # ---- holds
    o['ln_frac'] = float(hold.mean())
    if hold.sum():
        hs, he = t[hold], end[hold]
        # held-time fraction: union length approx via sampling at 20 ms
        grid = np.arange(0, dur, 0.02)
        cnt = np.searchsorted(np.sort(hs), grid, 'right') - np.searchsorted(np.sort(he), grid, 'right')
        o['ln_held_frac'] = float((cnt > 0).mean())
        o['ln_multi_held'] = float((cnt >= 2).mean())
        cnt_at = np.searchsorted(np.sort(hs), t - 1e-4, 'right') - np.searchsorted(np.sort(he), t - 1e-4, 'right')
        o['ln_notes_while_held'] = float((cnt_at > 0).mean())
        o['ln_len_p50'] = float(np.median(he - hs))
        re_ = np.sort(he)
        o['ln_release_d2_p97'] = float(np.percentile(window_counts(re_, 2.) / 2., 97))
    else:
        for k in ('ln_held_frac', 'ln_multi_held', 'ln_notes_while_held', 'ln_len_p50', 'ln_release_d2_p97'):
            o[k] = 0.
    # ---- bpm / gimmicks
    tm = c.get('timing') or []
    bpms = [x['bpm'] for x in tm if x.get('bpm')]
    if bpms:
        b = np.array(bpms, float)
        o['bpm_ratio'] = float(b.max() / max(b.min(), 1e-3))
        o['bpm_changes'] = len(b)
    else:
        o['bpm_ratio'] = 1.; o['bpm_changes'] = 0
    o['stops'] = sum(1 for x in tm if x.get('stop_us'))
    beats = np.array([n['beat'] for n in notes], float)
    rb = np.diff(beats[rows])
    rb = rb[rb > 1e-4]
    if len(rb):
        frac = (rb * 4) % 1  # off 16th grid
        o['offgrid16'] = float(((frac > .02) & (frac < .98)).mean())
        frac3 = (rb * 3) % 1
        o['triplet'] = float(((frac3 < .02) | (frac3 > .98)).mean() - ((frac < .02) | (frac > .98)).mean())
    else:
        o['offgrid16'] = 0.; o['triplet'] = 0.
    # ---- gauge-ish shape: last/first 20 % density
    o['last20_ratio'] = float((t > 0.8 * dur).sum() / (0.2 * N))
    o['first20_ratio'] = float((t < 0.2 * dur).sum() / (0.2 * N))
    d10 = window_counts(t, 10.) / 10.
    o['last_peak_ratio'] = float(d10[t > 0.8 * dur].max() / d10.max()) if (t > 0.8 * dur).any() else 0.
    # ---- DP sides
    if dp:
        s1 = (lane >= 8).mean()
        o['dp_side_ratio'] = float(min(s1, 1 - s1) / max(s1, 1 - s1, 1e-6))
        o['dp_side_pk_max'] = max(side_pk); o['dp_side_pk_min'] = min(side_pk)
        bins = np.arange(0, dur + 2, 2.)
        h0 = np.histogram(t[lane < 8], bins)[0]; h1 = np.histogram(t[lane >= 8], bins)[0]
        o['dp_side_corr'] = float(np.corrcoef(h0, h1)[0, 1]) if h0.std() > 0 and h1.std() > 0 else 0.
        both = (h0 > 0) & (h1 > 0)
        o['dp_both_active'] = float(both.mean())
        o['dp_burst_bothhands'] = float(np.percentile(np.minimum(h0, h1), 95) / 2.)
    return o



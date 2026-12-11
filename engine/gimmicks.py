"""Tempo-change head -> scroll gimmicks for the BMS writer (numpy only).

The tempo-change head gives, per 40 ms frame, P(tempo event) and P(STOP onset): WHERE the chart's scroll changes, not to
which BPM. Musical tempo changes come from the beat head (tempo.bms_tempo); the head's events become scroll gimmicks:

  change peaks (P > thr, >= min_gap_s apart) not within near_s of a musical change
      -> scroll ratio r for that segment (down, down, up, ...: 2**(-s), 2**(-s), 2**(+s)), back to the musical BPM at
         the next event or after hold_beats beats, whichever comes first;
  stop peaks (P > stop_thr) -> STOP of stop_beats beats (scroll_map.build_map trims it so no note starts inside it,
         and drops it if < 40 ms).

-> (changes [(t_s, bpm)], stops [(t_s, seconds)]) in audio time (the musical changes are NOT included; the caller
merges them). strength 0 -> nothing.
"""
import numpy as np

FRAME_S = 0.04


def peaks(p, thr, min_gap):
    """Local maxima above thr, greedy by height, at least min_gap frames apart -> sorted frame indices."""
    p = np.asarray(p, float)
    if len(p) < 3:
        return np.zeros(0, int)
    k = np.flatnonzero((p > thr) & (p >= np.r_[0, p[:-1]]) & (p > np.r_[p[1:], 0]))
    keep = []
    for i in k[np.argsort(-p[k])]:
        if all(abs(i - j) >= min_gap for j in keep):
            keep.append(int(i))
    return np.array(sorted(keep), int)


def snap(t, beat_fn, q):
    """Move audio time t to the nearest 1/q beat of the musical grid (beat_fn: time -> beat, monotonic)."""
    if beat_fn is None:
        return t
    b = float(beat_fn(t)); tb = round(b * q) / q
    lo, hi = t - 4., t + 4.
    for _ in range(50):
        m = (lo + hi) / 2
        if float(beat_fn(m)) < tb: lo = m
        else: hi = m
    return round((lo + hi) / 2, 4)


# typical tempo-change events per minute (incl. returns) at these quantiles of the requested strength
EVENT_RATE_Q = (0.1, 0.25, 0.5, 0.75, 0.9)
EVENT_RATE = {"SP": (0.55, 0.96, 2.00, 4.95, 11.91), "DP": (0.51, 0.96, 2.01, 5.21, 11.37)}


def n_for_request(u, mode, minutes):
    """Requested tempo-gimmick (soflan) strength u in [0, 1] -> number of gimmick starts (each start + its return = 2 change events)."""
    rate = float(np.interp(u, EVENT_RATE_Q, EVENT_RATE.get(mode, EVENT_RATE["SP"])))
    return max(1, int(round(rate * minutes / 2)))


def music_bpm_at(t, bpm0, music_changes):
    b = bpm0
    for tc, bc in sorted(music_changes):
        if tc <= t + 1e-9:
            b = bc
    return b


def gimmicks(p_change, p_stop, bpm0, music_changes=(), strength=1.0, thr=0.5, stop_thr=0.5, min_gap_s=0.5,
             near_s=0.25, hold_beats=8., stop_beats=.5, frame_s=FRAME_S, end_s=None, beat_fn=None,
             change_q=1, stop_q=2, n_events=None, n_stops=None, floor=0.1, stop_floor=0.01):
    """See module doc. p_change / p_stop: per-frame probabilities (sigmoid of the head's logits)."""
    s = float(np.clip(strength, 0., 2.))
    if s <= 0:
        return [], []
    mus = sorted((float(t), float(b)) for t, b in music_changes)
    mt = np.array([t for t, _ in mus]) if mus else np.zeros(0)
    gap = max(1, int(round(min_gap_s / frame_s)))
    # BPM changes snap to a beat, STOPs to a half beat
    pk = peaks(p_change, thr, gap)
    if n_events is not None:   # explicit request: the n_events highest peaks above floor
        pk = peaks(p_change, floor, gap); pk = np.sort(pk[np.argsort(-np.asarray(p_change)[pk])][:max(0, int(n_events))])
    ev = sorted(set(snap(float(k * frame_s), beat_fn, change_q) for k in pk))
    ev = [t for t in ev if t > 0.5 and not (len(mt) and np.min(np.abs(mt - t)) <= near_s)]
    end_s = end_s if end_s is not None else len(p_change) * frame_s
    changes = []
    for i, t in enumerate(ev):
        base = music_bpm_at(t, bpm0, mus)
        r = 2 ** (s if i % 3 == 2 else -s)   # mostly slow-downs, back to x1 after
        t_end = t + hold_beats * 60. / base
        nxt = [x for x in ev[i + 1:]] + [x for x in mt if x > t] + [end_s]
        t_end = min(t_end, min(nxt))
        if t_end - t < 0.1:
            continue
        changes.append((round(t, 4), round(base * r, 3)))
        if t_end < end_s - 1e-6 and not any(abs(t_end - x) < 1e-6 for x in ev[i + 1:]):
            changes.append((round(t_end, 4), round(music_bpm_at(t_end, bpm0, mus), 3)))
    stops = []
    sk = peaks(p_stop, stop_thr, gap)
    if n_stops is not None:   # explicit request: the n_stops highest STOP peaks above floor
        sk = peaks(p_stop, stop_floor, gap); sk = np.sort(sk[np.argsort(-np.asarray(p_stop)[sk])][:max(0, int(n_stops))])
    for k in sk:
        t = snap(float(k * frame_s), beat_fn, stop_q)
        if t <= 0.5:
            continue
        dur = stop_beats * 60. / music_bpm_at(t, bpm0, mus + changes)   # strength only scales the scroll, not the STOP length
        if dur >= 0.04:
            stops.append((round(t, 4), round(dur, 4)))
    return sorted(changes), stops

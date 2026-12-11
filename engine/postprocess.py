"""Post-processing of a decoded edge canvas [T, 16] (10 ms frames; edges 0 idle, 1 tap, 2 head, 3 hold, 4 tail,
5 tail + tap, 6 tail + new head, 7 head + tail) and segment stitching of best-of candidates.

  fix_short_ln         LNs shorter than k frames -> taps
  fix_jacks            fast same-lane repeats above a per-level budget: the later tap moves to a free key lane
  fix_scratch_repeats  fast scratch repeats above a per-level budget are removed
  chord_cap            key chords larger than a per-level chord-size quantile lose their excess taps
  stitch               per-window mix of candidates (lowest window statistic distance), cut where no hold is open
"""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
JACK_TAB = json.loads((DATA / "jack_table.json").read_text())       # per-level repeat rates per 100 notes by gap bucket
DECODE_TAB = json.loads((DATA / "decode_stats.json").read_text())   # per-level chord-size histograms
ON = np.array([0, 1, 1, 0, 0, 1, 1, 1], bool)                        # edges carrying a note onset


def fix_short_ln(cv, k):
    """cv: [..., T, lanes] uint8 edge canvas (numpy, modified copy returned); k: minimum LN length in frames (tail - head)."""
    if k <= 0:
        return cv
    out = cv.copy(); flat = out.reshape(-1, out.shape[-2], out.shape[-1]); n = 0
    for r in range(flat.shape[0]):
        X = flat[r]
        for l in range(X.shape[1]):
            col = X[:, l]; h = None
            for t in np.flatnonzero(col).tolist():
                e = int(col[t])
                if e in (4, 5, 6) and h is not None:
                    if t - h < k:
                        col[h] = 1 if col[h] == 2 else 5          # head -> tap (6 = tail + head -> tail + tap)
                        col[h + 1:t] = 0                           # drop holds
                        col[t] = {4: 0, 5: 1, 6: 2}[e]                 # tail -> nothing (5 keeps its tap, 6 its new head)
                        n += 1
                    h = None
                if int(col[t]) in (2, 6):
                    h = t
    fix_short_ln.last_count = n
    return out


def jack_rate(mode, level):
    t = JACK_TAB["per100"][mode]; ks = sorted(int(k) for k in t)
    b = int(np.clip(np.floor(level / 2) * 2, ks[0], ks[-1]))
    while str(b) not in t: b -= 2
    return np.array(t[str(b)])


def fix_jacks(cv, mode, level, slack=1.5, win=12, seed=0, prefer="trill"):
    """cv [T, 16] edge canvas (copy returned). Returns (canvas, stats)."""
    out = cv.copy(); rng = np.random.default_rng(seed); edges = JACK_TAB["buckets_frames"]
    sides = [list(range(7))] + ([list(range(8, 15))] if mode == "DP" else [])
    on = ON[out[:, :16].astype(int)]; n = max(int(on.sum()), 1)
    allow = np.floor(jack_rate(mode, level) * slack * n / 100).astype(int)
    st = {"notes": n, "allow": allow.tolist(), "found": [0, 0, 0], "moved": [0, 0, 0], "stuck": 0}
    J = []   # (gap, t, lane) of key jacks onto a TAP
    for s in sides:
        for l in s:
            t = np.flatnonzero(on[:, l])
            for a, b in zip(t[:-1], t[1:]):
                g = b - a
                if g < edges[-1]:
                    k = int(np.searchsorted(edges, g, "right") - 1); st["found"][k] += 1
                    if out[b, l] == 1: J.append((k, int(b), l, rng.random()))
    for k in range(3):
        cand = sorted([j for j in J if j[0] == k], key=lambda j: j[3])
        excess = st["found"][k] - allow[k]
        for _, t, l, _ in cand:
            if excess <= 0: break
            prev = np.flatnonzero(out[max(0, t - edges[k + 1]):t, l] != 0)
            if not len(prev) or out[t, l] != 1: excess -= 1; continue   # an earlier move already broke this jack
            side = next(s for s in sides if l in s)
            lo, hi = max(0, t - win), min(len(out), t + win + 1)
            busy = (out[lo:hi, :16] != 0).any(0)
            free = [m for m in side if m != l and not busy[m]]
            if not free: st["stuck"] += 1; continue
            m = free[rng.integers(len(free))]
            if prefer == "trill":   # the side's most recent other onset lane before t -> forms an alternation (trill) with l
                on_s = ON[out[max(0, t - 30):t, side].astype(int)]
                rec = [side[i] for i in np.flatnonzero(on_s.any(0))]
                last = {side[i]: int(np.flatnonzero(on_s[:, i])[-1]) for i in range(len(side)) if on_s[:, i].any()}
                cand = sorted([x for x in free if x in last], key=lambda x: -last[x])
                if cand: m = cand[0]
            out[t, m] = 1; out[t, l] = 0; st["moved"][k] += 1; excess -= 1
    return out, st


def scratch_rate(mode, level):
    t = JACK_TAB["scr_per100"][mode]; ks = sorted(int(k) for k in t)
    b = int(np.clip(np.floor(level / 2) * 2, ks[0], ks[-1]))
    while str(b) not in t: b -= 2
    return np.array(t[str(b)])


def fix_scratch_repeats(cv, mode, level, slack=1.5, seed=0):
    """Same budget as fix_jacks on the scratch lanes (gap buckets < 60 / 60-90 / 90-120 ms); excess repeat TAPS are deleted
    (a scratch cannot change lane)."""
    out = cv.copy(); rng = np.random.default_rng(seed); edges = JACK_TAB["buckets_frames"]
    on = ON[out[:, :16].astype(int)]; n = max(int(on.sum()), 1)
    allow = np.floor(scratch_rate(mode, level) * slack * n / 100).astype(int)
    st = {"allow": allow.tolist(), "found": [0, 0, 0], "removed": [0, 0, 0]}; J = []
    for l in ([7] if mode == "SP" else [7, 15]):
        t = np.flatnonzero(on[:, l])
        for a, b in zip(t[:-1], t[1:]):
            if b - a < edges[-1]:
                k = int(np.searchsorted(edges, b - a, "right") - 1); st["found"][k] += 1
                if out[b, l] == 1: J.append((k, int(b), l, rng.random()))
    for k in range(3):
        excess = st["found"][k] - allow[k]
        for _, t, l, _ in sorted([j for j in J if j[0] == k], key=lambda j: j[3]):
            if excess <= 0: break
            if not (out[max(0, t - edges[k + 1]):t, l] != 0).any() or out[t, l] != 1: excess -= 1; continue
            out[t, l] = 0; st["removed"][k] += 1; excess -= 1
    return out, st


def row(mode, level):
    t = DECODE_TAB[mode]; ks = sorted(int(k) for k in t)
    b = int(np.clip(np.floor(level / 2) * 2, ks[0], ks[-1]))
    while str(b) not in t: b -= 2
    return t[str(b)]


def sides(mode):
    return [(list(range(7)), 7)] + ([(list(range(8, 15)), 15)] if mode == "DP" else [])


def chord_cap(cv, mode, level, q=.995, seed=0):
    out = cv.copy(); rng = np.random.default_rng(seed); h = np.cumsum(row(mode, level)["chord"]); h = h / h[-1]
    cap = int(np.searchsorted(h, q) )   # smallest k with P(chord <= k) >= q
    on = ON[out.astype(int)]; removed = 0
    for keys, _ in sides(mode):
        for t in np.flatnonzero(on[:, keys].sum(1) > cap):
            ls = [l for l in keys if on[t, l]]; taps = [l for l in ls if out[t, l] == 1]
            jack = [l for l in taps if on[max(0, t - 12):t, l].any()]
            order = jack + [l for l in rng.permutation(taps).tolist() if l not in jack]
            for l in order[:len(ls) - cap]:
                out[t, l] = 0; on[t, l] = False; removed += 1
    return out, {"cap": cap, "removed": removed}


def _holds(notes, T):
    m = np.zeros(T + 1, bool)
    for ms, dur, _, _ in notes:
        if dur > 0:
            a, b = ms // 10, min(T, (ms + dur) // 10 + 1); m[a:b] = True
    return m


def stitch(cands, notes_fn, sd_fn, want_level, T, W=3, tol=1., max_shift=60, best=None):
    """cands: dicts with canvas, level, bad. notes_fn(canvas) -> notes; sd_fn(notes, dur_s) -> stat distance.
    Returns (list of stitched canvases, info). With best given (the single-candidate pick), every mix of the per-window SD winner
    and best's own window is returned (2^W - 1 variants; caller scores them with the full pick objective and keeps the min)."""
    import itertools
    pool = [c for c in cands if c["bad"] < 1e8 and c["level"] is not None and abs(c["level"] - want_level) <= tol]
    if best is not None and not any(c is best for c in pool): pool.append(best)
    if len(pool) < 2: return [], {"pool": len(pool)}
    nts = [notes_fn(c["canvas"]) for c in pool]
    bounds = [T * i // W for i in range(W + 1)]
    pick = []
    for w in range(W):
        a, b = bounds[w], bounds[w + 1]
        sds = [sd_fn([(x[0] - a * 10, *x[1:]) for x in ns if a * 10 <= x[0] < b * 10], (b - a) / 100.) for ns in nts]
        pick.append(int(np.argmin(sds)))
    bi = next((k for k, c in enumerate(pool) if c is best), None)
    assigns = {tuple(pick)} if bi is None else {tuple(pick[w] if m else bi for w, m in enumerate(ms))
                                                for ms in itertools.product((0, 1), repeat=W)}
    assigns = [s for s in assigns if len(set(s)) > 1]
    holds = [_holds(ns, T) for ns in nts]
    outs, infos = [], []
    for s in sorted(assigns):
        cuts = [0]
        for w in range(1, W):
            i, j, f0 = s[w - 1], s[w], bounds[w]
            if i == j: cuts.append(f0); continue
            ok = [f for f in sorted(range(max(1, f0 - max_shift), min(T - 1, f0 + max_shift) + 1), key=lambda f: abs(f - f0))
                  if not holds[i][f] and not holds[j][f] and not holds[i][f - 1] and not holds[j][f - 1]]
            if not ok: break
            cuts.append(ok[0])
        else:
            cuts.append(T); out = np.array(pool[s[0]]["canvas"]).copy()
            for w in range(W):
                a, b = cuts[w], cuts[w + 1]; out[a:b] = np.asarray(pool[s[w]]["canvas"])[a:b]
            outs.append(out); infos.append({"assign": list(s), "cuts": cuts[1:-1], "offsets": [pool[k]["offset"] for k in s]})
    return outs, {"pool": len(pool), "sd_pick": pick, "variants": infos}

"""Terms of the best-of pick that compare a candidate with reference charts of the requested mode and level:

  sd   statistic distance: mean over chart statistics (chart_stats) of min(|stat - median| / IQR, 5), reference =
       charts of the mode within +-3 levels (data/chart_stats.npz)
  pjs  pattern divergence: Jensen-Shannon divergence between the candidate's local pattern histogram (chord shapes,
       transitions by gap, triples, presses while an LN is held, DP cross chords) and the reference rates of the
       mode x level band (data/pattern_table.json)
"""
import collections
import json
from pathlib import Path

import numpy as np

import chart_stats as CS

DATA = Path(__file__).resolve().parent / "data"
_G = np.load(DATA / "chart_stats.npz")
GS = {m: (_G[f"{m}_level"], _G[f"{m}_X"]) for m in ("SP", "DP")}
SD_USE = [CS.NAMES.index(k) for k in ("nps", "chord_mean", "chord3_share", "jack125_share", "jack60_share", "flam30_share", "scr_share",
                                       "ln_share", "peak2s_ratio", "key_lane_entropy", "ioi_cv", "trill_share", "max_chord")]
DP_USE = [CS.NAMES.index("dp_both_share"), CS.NAMES.index("dp_mirror_share")]
W_SD = .2


def stat_ref(mode, level, w=3.):
    lv, X = GS[mode]; s = np.abs(lv - level) <= w
    while s.sum() < 40: w += 1; s = np.abs(lv - level) <= w
    med = np.nanmedian(X[s], 0); iqr = np.nanpercentile(X[s], 75, 0) - np.nanpercentile(X[s], 25, 0)
    return med, np.maximum(iqr, 1e-3)


def sd(notes, mode, level, dur_s):
    fx = CS.feats(notes, mode, dur_s); med, iqr = stat_ref(mode, level)
    use = SD_USE + (DP_USE if mode == "DP" else [])
    z = np.abs(fx[use] - med[use]) / iqr[use]
    return float(np.nanmean(np.minimum(z, 5.))) if np.isfinite(z).any() else 5.


ON = np.array([0, 1, 1, 0, 0, 1, 1, 1], bool)
REF = json.load(open(DATA / "pattern_table.json"))
GB = [0, 4, 7, 10, 13, 19, 26, 10 ** 9]


def gb(g): return next(i for i in range(len(GB) - 1) if GB[i] <= g < GB[i + 1])


def canon(m): r = int("{:07b}".format(m)[::-1], 2); return min(m, r)


def rel(a, b):
    if (a & b): return "jack"
    A = [i for i in range(7) if a >> i & 1]; Bl = [i for i in range(7) if b >> i & 1]
    if all(min(abs(x - y) for y in A) == 1 for x in Bl): return "adj"
    return "far"


def patterns(cv, mode):
    cv = np.asarray(cv)[:, :16].astype(int); on = ON[cv]; H = collections.Counter()
    sides = [(list(range(7)), 7)] + ([(list(range(8, 15)), 15)] if mode == "DP" else [])
    for keys, sc in sides:
        km = (on[:, keys] * (1 << np.arange(7))).sum(1); s = on[:, sc]
        fr = np.flatnonzero((km > 0) | s)
        for t in fr:
            if km[t]: H[("shape", canon(int(km[t])), int(s[t]))] += 1
        prev = None; prel = None
        for t in fr:
            if prev is not None:
                g = t - prev; r = rel(int(km[prev]), int(km[t])) if km[prev] and km[t] else "scr"
                H[("trans", gb(g), min(bin(km[prev]).count("1"), 3), min(bin(km[t]).count("1"), 3), r, int(s[prev]), int(s[t]))] += 1
                if prel is not None: H[("tri", prel[0], r, int(abs(g - prel[1]) <= 1))] += 1
                prel = (r, g)
            prev = t
        held = np.isin(cv[:, keys], [2, 3, 6])     # head / hold / tail+head: lane busy with an LN at t
        for t in fr:
            hc = int((held[t] & ~on[t, keys]).sum())
            if hc: H[("ln", min(hc, 3), min(int(on[t, keys].sum()), 3))] += 1
    if mode == "DP":
        a = on[:, :7].sum(1); b = on[:, 8:15].sum(1); both = (a > 0) & (b > 0)
        for t in np.flatnonzero(both):
            mir = int((on[t, :7] & on[t, 8:15]).sum()); H[("cross", min(int(a[t]), 3), min(int(b[t]), 3), min(mir, 2))] += 1
    return H, int(on.sum())


def ref(mode, level):
    ks = sorted(int(k.split(":")[1]) for k in REF if k.startswith(mode))
    b = int(np.clip(np.floor(level / 4) * 4, ks[0], ks[-1]))
    while f"{mode}:{b}" not in REF: b -= 4
    return REF[f"{mode}:{b}"]["rate"]


def pjs(canvas, mode, level):
    h, n = patterns(canvas, mode); r = ref(mode, level)
    hv = {repr(k): 100 * v / max(n, 1) for k, v in h.items()}; ks = set(hv) | set(r)
    p = np.array([hv.get(k, 0) for k in ks]) + .01; q = np.array([r.get(k, 0) for k in ks]) + .01
    p /= p.sum(); q /= q.sum(); m = (p + q) / 2
    return float(.5 * (p * np.log(p / m)).sum() + .5 * (q * np.log(q / m)).sum())

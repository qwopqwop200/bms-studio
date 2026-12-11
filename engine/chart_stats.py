"""Chart statistics on note lists [(ms, hold_ms, lane 0..7, side 0/1)] (style.style_cond.canvas_notes output).
Lane 7 of each side is the turntable."""
import numpy as np

SCR = 7   # lane 7 of a side = turntable
NAMES = ["nps", "chord_mean", "chord3_share", "jack125_share", "jack60_share", "flam30_share", "scr_share", "ln_share", "ln_len_ms",
         "peak2s_ratio", "key_lane_entropy", "ioi_cv", "gap1s_share", "dp_both_share", "dp_mirror_share", "max_chord", "trill_share"]


def feats(notes, mode, dur_s):
    n = len(notes)
    if n < 4:
        return np.full(len(NAMES), np.nan, np.float32)
    t = np.array([x[0] for x in notes], float); cn = np.array([x[1] for x in notes], float)
    lane = np.array([x[2] for x in notes]); side = np.array([x[3] for x in notes])
    key = lane + 8 * side
    ut, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    f = {}
    f["nps"] = n / dur_s
    f["chord_mean"] = cnt.mean(); f["chord3_share"] = float((cnt >= 3).mean()); f["max_chord"] = float(cnt.max())
    jack125 = jack60 = 0
    trill = 0
    for k in np.unique(key):
        tk = np.sort(t[key == k]); d = np.diff(tk)
        jack125 += int((d <= 125).sum()); jack60 += int((d <= 60).sum())
    f["jack125_share"] = jack125 / n; f["jack60_share"] = jack60 / n
    du = np.diff(ut)
    f["flam30_share"] = float((du <= 30).mean()) if len(du) else 0.
    f["ioi_cv"] = float(du.std() / max(du.mean(), 1e-6)) if len(du) > 2 else 0.
    f["gap1s_share"] = float(du[du > 1000].sum() / max(ut[-1] - ut[0], 1.)) if len(du) else 0.
    scr = lane == SCR
    f["scr_share"] = float(scr.mean()); f["ln_share"] = float((cn > 0).mean()); f["ln_len_ms"] = float(cn[cn > 0].mean()) if (cn > 0).any() else 0.
    h, _ = np.histogram(t, bins=max(1, int(dur_s / 2)), range=(t.min(), t.min() + 2000 * max(1, int(dur_s / 2))))
    f["peak2s_ratio"] = float(h.max() / max(h.mean(), 1e-6))
    kl = key[~scr]; pk = np.bincount(kl, minlength=16).astype(float); pk = pk[pk > 0] / max(pk.sum(), 1)
    f["key_lane_entropy"] = float(-(pk * np.log(pk)).sum() / np.log(14 if mode == "DP" else 7))
    # trill: alternating two lanes within 150 ms, consecutive single notes
    single = ut[cnt == 1]; ks = np.array([key[inv == i][0] for i in np.flatnonzero(cnt == 1)]) if (cnt == 1).any() else np.array([])
    if len(ks) > 3:
        alt = (ks[2:] == ks[:-2]) & (ks[1:-1] != ks[2:]) & (np.diff(single)[1:] <= 150)
        trill = float(alt.mean())
    f["trill_share"] = trill
    if mode == "DP":
        both = mirror = tot = 0
        for i in range(len(ut)):
            m = inv == i; s0 = set(lane[m & (side == 0)]); s1 = set(lane[m & (side == 1)])
            tot += 1
            if s0 and s1:
                both += 1; mirror += int(s0 == s1)
        f["dp_both_share"] = both / tot; f["dp_mirror_share"] = mirror / max(both, 1)
    else:
        f["dp_both_share"] = np.nan; f["dp_mirror_share"] = np.nan
    return np.array([f[k] for k in NAMES], np.float32)

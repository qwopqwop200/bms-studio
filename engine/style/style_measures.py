"""Style measures on a time window of a rhythm chart.

A chart is a list of notes (time, hold length, lane, side[, flag]) plus a tempo
map. For any window [t0, t0 + L) six measures are computed:

- density: note density (presses plus hold releases) per second.
- peak:    densest one-second bin plus densest three-second span.
- scratch: weighted turntable density per second (fast repeats, holds and
           flagged notes weigh more).
- chord:   weight of simultaneous-note rows, on a two-minute basis.
- hold:    weight of hold notes, by what is played while they are held.
- tempo:   weight of notes shortly after a tempo change, scaled by the size
           of the change.

Raw values are mapped to a piecewise-linear output scale per play mode.
"""
import json
import math
from pathlib import Path

import numpy as np

KEYS = ("density", "peak", "scratch", "chord", "hold", "tempo")

# Piecewise-linear breakpoints (p0, p1, p2, p3) per mode and key, from the data table.
SCALE = json.load(open(Path(__file__).resolve().parent.parent / "data" / "style_table.json"))["scale"]

TURNTABLE = 7


def merge_rows(notes, tol=4):
    """Snap notes within `tol` ms of a row start onto that row; hold releases keep their time."""
    ordered = sorted(notes)
    if tol == 0:
        return ordered
    out = []
    row_t = None
    for t, hold, lane, side, *flag in ordered:
        if row_t is None or t - row_t > tol:
            row_t = t
        h = hold + (t - row_t) if hold > 0 else 0
        out.append((row_t, h, lane, side, *flag))
    return out


def scale(x, bp, cap):
    """Piecewise-linear map of a raw value onto the output scale (2 decimals, truncated)."""
    p0, p1, p2, p3 = bp
    if x <= p0:
        r = min(max(x / p0, 0.), 1.)
    elif x <= p1:
        r = 1. + .5 * (x - p0) / (p1 - p0)
    elif x <= p2:
        r = 1.5 + .25 * (x - p1) / (p2 - p1)
    else:
        q = (x - p2) / (p3 - p2)
        r = 1.75 + .25 * (min(q, 1.) if cap else q)
    return int(r * 10000) / 100.


def _prefix(values):
    """Prefix sums with a leading zero."""
    return np.concatenate([np.zeros(1, np.float64), np.cumsum(np.asarray(values, np.float64))])


class Windows:
    """Per-chart precomputation; `window()` evaluates one time window."""

    def __init__(self, notes, tempo, mode, tol=4, p=0.2):
        self.mode = mode
        self.p = p
        merged = merge_rows(notes, tol)
        self._notes = merged

        # Plain Python lists for the scalar loops, numpy arrays for vector work.
        tl = [n[0] for n in merged]
        hl = [n[1] for n in merged]
        ll = [n[2] for n in merged]
        sl = [n[3] for n in merged]
        fl = [n[4] if len(n) > 4 else 0 for n in merged]
        self._tl, self._ll, self._sl = tl, ll, sl

        self.t = np.array(tl, dtype=np.int64)
        self.hold = np.array(hl, dtype=np.int64)
        self.end = self.t + self.hold
        self.lane = np.array(ll, dtype=np.int64)
        self.side = np.array(sl, dtype=np.int64)
        self.flag = np.array(fl, dtype=np.int64)
        self.is_hold = self.hold > 0
        self.rel = np.sort(self.end[self.is_hold])

        # Turntable weight per note.
        tw = np.zeros(len(merged), np.float64)
        last = 0
        for i in range(len(merged)):
            if ll[i] == TURNTABLE:
                t = tl[i]
                w = max(0., 300. - (t - last)) / 1000. + 1.
                tw[i] = w * (2 if hl[i] > 0 else 1) + (w if fl[i] == 1 else 0.)
                last = t
        self.tw = tw
        self.ctw = _prefix(tw)

        # Row weight: rows of several simultaneous notes.
        self.row_t, count = np.unique(self.t, return_counts=True)
        row_val = np.where(count > 1, (count - 1.) ** 1.2, 0.)
        self.crow = _prefix(row_val)

        # Tempo-change weight per note.
        events = [(bt, 1, i, bpm) for i, (bt, bpm) in enumerate(tempo)]
        events += [(tl[i], 2, i, None) for i in range(len(merged))]
        tc = np.zeros(len(merged), np.float64)
        prev, tch, mult = 0, 0, 1.
        for et, kind, i, bpm in sorted(events):
            if kind == 1:
                b = int(bpm + .5)
                if b != prev:
                    if prev > 0:
                        lo = min(prev, b)
                        ratio = min(max(prev, b) / lo - 1., 1.25) if lo > 0 else 1.25
                        mult = math.log10(ratio + .01) / 2.2 + 1.
                    prev = b
                    tch = et
            elif tch and et <= tch + 2000:
                tc[i] = (tch - et + 2000) / 100. * mult
        self.tc = tc
        self.ctc = _prefix(tc)

        # Hold value of each hold note over its full length.
        self.hold_idx = np.flatnonzero(self.is_hold)
        self.hold_val = np.array(
            [self.hold_value(int(i), int(self.end[i])) for i in self.hold_idx], dtype=np.float64)
        self.chv = _prefix(self.hold_val)

    def hold_value(self, i, t1):
        """Weight of hold note `i` pressed at t[i] and held until `t1`."""
        tl, ll, sl = self._tl, self._ll, self._sl
        t0, l0, s0 = tl[i], ll[i], sl[i]
        a = int(np.searchsorted(self.t, t0, 'left'))
        b = int(np.searchsorted(self.t, t1 + 1, 'right'))
        p = self.p
        acc = 0.
        left = right = False
        for j in range(a, b):
            tj, lj, sj = tl[j], ll[j], sl[j]
            side_w = .5 if sj != s0 else 1.
            # Notes at the release moment.
            if p and abs(tj - t1) <= 1 and tj > t0:
                acc += p * side_w
                continue
            # Notes played while holding (the press row counts less).
            if t0 <= tj < t1:
                acc += (.75 if tj == t0 else 1.) * side_w
            # Keys on both sides of the held key on the same side.
            if t0 < tj < t1 and sj == s0 and lj != TURNTABLE:
                left |= lj < l0
                right |= lj > l0
        return (1.1 if left and right else 1.) * acc

    def window(self, t0, L, cap=False):
        """Return (scaled, raw) measure dicts for the window [t0, t0 + L)."""
        t1 = t0 + L
        a = int(np.searchsorted(self.t, t0, 'left'))
        b = int(np.searchsorted(self.t, t1, 'left'))
        if b <= a:
            return {k: 0. for k in KEYS}, {k: 0. for k in KEYS}

        # Holds pressed in the window; releases inside it count as extra notes.
        hold_idx = self.hold_idx
        held = hold_idx[(hold_idx >= a) & (hold_idx < b)]
        held_end = self.end[held]
        released = held_end < t1
        n = (b - a) + int(released.sum())
        notes = n * 1000. / L

        # Densest 1 s bin plus densest 3 s span (each 8-bit wrapped/clipped).
        x = np.concatenate([self.t[a:b], held_end[released]]) - t0
        bins = np.minimum(np.bincount(x // 1000, minlength=3), 255)
        if len(bins) >= 3:
            three = np.convolve(bins, np.ones(3, np.int64), 'valid')
        else:
            three = np.array([bins.sum()])
        peak = int(bins.max()) + int((three & 255).max())

        scratch = int(self.ctw[b] - self.ctw[a]) * 1000. / L

        # Rows in the window, last row left out.
        r0 = int(np.searchsorted(self.row_t, t0, 'left'))
        r1 = int(np.searchsorted(self.row_t, t1, 'left'))
        chord = float(self.crow[max(r1 - 1, r0)] - self.crow[r0])

        # Holds pressed in the window; ones running past the end are cut at t1 - 1.
        k0 = int(np.searchsorted(hold_idx, a, 'left'))
        k1 = int(np.searchsorted(hold_idx, b, 'left'))
        charge = float(self.chv[k1] - self.chv[k0])
        for k in range(k0, k1):
            i = int(hold_idx[k])
            if self.end[i] >= t1:
                charge += self.hold_value(i, t1 - 1) - self.hold_val[k]
        charge = float(charge)

        soflan = float(self.ctc[b] - self.ctc[a])

        # Sums on a two-minute basis.
        k = 120. * 1000. / L
        raw = {"density": notes, "peak": peak, "scratch": scratch,
               "chord": chord, "hold": charge, "tempo": soflan}
        for key in ("chord", "hold", "tempo"):
            raw[key] *= k

        table = SCALE[self.mode]
        scaled = {key: scale(raw[key], table[key], cap) for key in KEYS}
        return scaled, raw

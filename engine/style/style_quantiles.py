"""Level-conditional quantiles of the style measures: u = F(x | level) in [0, 1].

Tags: chord, hold, scratch, peak (scaled window measures), burst = peak / density, tempo. A value is compared in
x = log(1 + value) (burst: log(ratio)). hold and tempo are zero-inflated: a zero value is "absent" and u is
defined on the positive part only.

The table holds, on a grid of levels, 101 quantiles of x plus the local slope of x against the level; a lookup moves
the two neighbouring grid rows to the requested level along their slopes and interpolates between them.
"""
import json
from pathlib import Path

import numpy as np

TABLE = Path(__file__).resolve().parent.parent / "data" / "style_table.json"
TAGS = ("chord", "hold", "scratch", "burst", "tempo", "peak")
ZERO_TAGS = ("hold", "tempo")


def tag_value(measures, tag):
    """Value of one tag from a dict of scaled window measures."""
    if tag == "burst":
        return measures["peak"] / max(measures["density"], 1e-6) if measures["density"] > 0 else 0.
    return measures[tag]


def to_x(tag, v):
    return float(np.log(max(v, 1e-6))) if tag == "burst" else float(np.log1p(max(v, 0.)))


def from_x(tag, x):
    return float(np.exp(x)) if tag == "burst" else float(np.expm1(x))


class Quantiles:
    def __init__(self, path=TABLE):
        self.t = json.load(open(path))
        self.qs = np.array(self.t["quantile_levels"])

    def _row(self, mode, tag, d):
        T = self.t["modes"][mode]
        g = np.array(T["grid"])
        Q = np.array(T["tags"][tag]["q"])
        P = np.array(T["tags"][tag]["p_present"])
        Sl = np.array(T["tags"][tag]["slope"])
        dc = float(np.clip(d, g[0], g[-1]))
        j = int(np.clip(np.searchsorted(g, dc) - 1, 0, len(g) - 2))
        a = (dc - g[j]) / (g[j + 1] - g[j])
        q = (1 - a) * (Q[j] + Sl[j] * (d - g[j])) + a * (Q[j + 1] + Sl[j + 1] * (d - g[j + 1]))
        return q, (1 - a) * P[j] + a * P[j + 1]

    def to_u(self, mode, tag, value, d):
        """-> (present, u); a zero value of a zero-inflated tag is (False, None)."""
        if tag not in self.t["modes"][mode]["tags"]:
            return True, None
        if tag in ZERO_TAGS and value <= 0:
            return False, None
        q, _ = self._row(mode, tag, d)
        q = np.maximum.accumulate(q)
        return True, float(np.interp(to_x(tag, value), q, self.qs, left=0., right=1.))

    def from_u(self, mode, tag, u, d):
        """Target value at level d for quantile u (positive part for zero-inflated tags)."""
        q, _ = self._row(mode, tag, d)
        return from_x(tag, float(np.interp(u, self.qs, np.maximum.accumulate(q))))

    def p_present(self, mode, tag, d):
        return float(self._row(mode, tag, d)[1])

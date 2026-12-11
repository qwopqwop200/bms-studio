"""Style measurement of generated charts and the model's 29-value condition vector.

measure(): level (level predictor on the chart) + per-tag quantiles u (style_quantiles) of the window measures
(style_measures). encode(): writes level and the requested tag values into a condition vector.

Condition layout (strength column 3 + i, "given" column 16 + i, i = SLOT index):
  [0] level / 40;  chords <- chord u;  scratch <- scratch u;  trills <- hold present (always given);
  holds <- hold u;  stamina <- tempo present;  gimmick <- tempo u.  Density slots are never given (density
  is steered at decode time). Other slots keep the caller's values.
"""
import numpy as np

from . import style_measures as SM
from . import style_quantiles as SQ

SLOT = dict(density_burst=0, stamina=1, chords=2, stairs=3, jacks=4, trills=5, scratch=6, holds=7, rhythm=8,
            gimmick=9, one_hand=10, independence=11, landing_span=12)
CLEARED = ("density_burst", "stamina", "chords", "trills", "scratch", "holds", "gimmick", "independence",
           "landing_span")
ZERO = {k: 0. for k in SM.KEYS}


class StyleCond:
    def __init__(self):
        from level import crop as CL, features as FE, predict as LP
        self.CL, self.FE, self.LP = CL, FE, LP
        self.Q = SQ.Quantiles()

    def measure(self, chart, mode, notes, start_f, frames, fallback_level, tol=4):
        """chart: synthetic chart dict (timing / metadata) of the song; notes: (abs ms, hold ms, lane 0..7, side).
        -> dict(level, u {tag: float | None}, present {tag: bool}, measures)."""
        g = dict(chart, notes=[self._note(chart, n) for n in notes])
        tempo = [(int(round(x["time_us"] / 1000)), x["bpm"]) for x in chart["timing"]]
        win = SM.Windows(notes, tempo, mode, tol=tol) if notes else None
        t0, L = start_f * 10, max(frames, 1) * 10
        level = None
        try:
            c = self.CL.crop_chart(g, t0 * 1000, L * 1000)
            if sum(n["kind"] in ("tap", "hold") for n in c["notes"]) >= 10:
                feat = self.FE.all_features(c)
                level = self.LP.level_of(feat, mode)
        except Exception:
            level = None
        if level is None or not np.isfinite(level):
            level = fallback_level
        meas = win.window(t0, L)[0] if win is not None else dict(ZERO)
        u, present = {}, {}
        for t in SQ.TAGS:
            present[t], u[t] = self.Q.to_u(mode, t, SQ.tag_value(meas, t), level)
        return dict(level=float(level), u=u, present=present, measures=meas)

    def _note(self, chart, n):
        t, hold, lane, side = n[:4]
        b, _ = self.CL.beat_at(chart["timing"], t * 1000)
        d = dict(time_us=t * 1000, beat=b, lane=lane + 8 * side, side=side, kind="hold" if hold > 0 else "tap",
                 end_us=None, end_beat=None, control="key", ln_type=None, release_required=None)
        if hold > 0:
            d["end_us"] = (t + hold) * 1000
            d["end_beat"] = self.CL.beat_at(chart["timing"], (t + hold) * 1000)[0]
        return d

    @staticmethod
    def encode(cond, m, spec):
        """Condition vector from a measurement / request m (level, u, present) and spec {tag: given}."""
        out = np.asarray(cond, np.float32).copy()
        out[0] = m["level"] / 40
        u, pr = m["u"], m["present"]
        for name in CLEARED:
            i = SLOT[name]
            out[3 + i] = out[16 + i] = 0.

        def put(name, value, on):
            i = SLOT[name]
            if on:
                out[3 + i], out[16 + i] = value, 1.
        put("trills", float(pr["hold"]), True)
        put("holds", u["hold"] if pr["hold"] else 0., pr["hold"] and spec["hold"])
        put("chords", u["chord"], spec["chord"])
        put("scratch", u["scratch"], spec["scratch"])
        put("stamina", float(pr["tempo"]), spec["tempo"])
        put("gimmick", u["tempo"] if pr["tempo"] else 0., spec["tempo"] and pr["tempo"])
        return out


class EncodingError(ValueError):
    pass


# edge id -> (state before, state after, event bits: 1 tap, 2 head, 4 tail); state 1 = inside a hold
EDGES = ((0, 0, 0), (0, 0, 1), (0, 1, 2), (1, 1, 0), (1, 0, 4), (1, 0, 5), (1, 1, 6), (0, 0, 6))


def events_from_edges(edges, mode):
    """Edge canvas [T, lanes] -> sorted events (t_s, lane, kind 0 tap / 1 head / 2 tail)."""
    lanes = 8 if mode == 'SP' else 16
    events = []
    state = [0] * lanes
    for t in range(len(edges)):
        for lane in range(lanes):
            edge = int(edges[t, lane])
            before, after, mask = EDGES[edge]
            if state[lane] != before:
                raise EncodingError('Noncontiguous initial-idle edge path')
            for kind in range(3):
                if mask & (1 << kind):
                    eps = 1e-6 if (edge == 6 and kind == 1) or (edge == 7 and kind == 2) or (edge == 5 and kind == 0) else 0.
                    events.append((t / 100 + eps, lane, kind))
            state[lane] = after
    return tuple(sorted(events))


def canvas_notes(canvas, mode, start_f=0):
    """Canvas [T, 16] (10 ms frames, edge-coded lanes) -> notes (abs ms, hold ms, lane 0..7, side)."""
    lanes = 8 if mode == "SP" else 16
    ev = events_from_edges(np.asarray(canvas)[:, :lanes], mode)
    out, open_ = [], {}
    for t, lane, kind in ev:
        ms = int(round(t * 1000)) + start_f * 10
        if kind == 0:
            out.append((ms, 0, lane % 8, lane // 8))
        elif kind == 1:
            open_[lane] = ms
        elif lane in open_:
            h = open_.pop(lane)
            out.append((h, max(1, ms - h), lane % 8, lane // 8))
    for lane, h in open_.items():                     # hold still pressed at the window end
        out.append((h, max(1, (len(canvas) + start_f) * 10 - 1 - h), lane % 8, lane // 8))
    return sorted(out)

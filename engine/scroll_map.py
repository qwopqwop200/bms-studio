"""Scroll tempo map for BMS output: tempo-gimmick BPM changes and STOPs on top of the musical grid (numpy only).

Notes keep their audio time. The musical grid (chart_io.Grid) decides where notes snap; this map only decides how chart
beats relate to time, i.e. what a player scrolls. A note at audio time t is written at the chart beat x with
time_of_beat(x) = t (+ the chart time of audio 0), so changing the map changes the scroll but never the timing.

Map representation (what the player computes): beat 0 = start of bar 0, initial BPM = main BPM, events sorted by beat:
  (beat, bpm_after or None, stop48)   stop48 = #STOP value in 1/48 beat (1/192 of a 4/4 bar) at the BPM after the event
Chart time of beat x = sum of beat spans / (bpm / 60) + stops passed (a STOP at beat b holds the scroll at b).
"""
import math

import numpy as np

EVENT_GRID = 48        # events (BPM changes, gimmicks) snap to 1/48 beat of the current scroll


class TempoMap:
    def __init__(self, bpm0, events=()):
        self.bpm0 = float(bpm0)
        self.events = sorted(events, key=lambda e: e[0])
        # segment table: (beat_start, chart_time_at_start_after_stop, bpm)
        self.seg = [(0., 0., self.bpm0)]
        self.stops = []                     # (beat, chart_time_start, seconds)
        b, t, bpm = 0., 0., self.bpm0
        for beat, nb, s48 in self.events:
            t += (beat - b) * 60. / bpm
            b = beat
            if nb:
                bpm = float(nb)
            if s48:
                dur = s48 / 48. * 60. / bpm
                self.stops.append((beat, t, dur))
                t += dur
            self.seg.append((b, t, bpm))

    def time_of_beat(self, x):
        """Chart time (s from bar 0) at which beat x is reached (notes on a STOP's beat play at the stop start)."""
        k = max(i for i, s in enumerate(self.seg) if s[0] <= x + 1e-12)
        b, t, bpm = self.seg[k]
        if abs(x - b) < 1e-12:   # exactly on an event beat: the time the scroll arrives (before its stop)
            for sb, st, _ in self.stops:
                if abs(sb - x) < 1e-12:
                    return st
        return t + (x - b) * 60. / bpm

    def beat_of_time(self, T):
        """Inverse (inside a STOP -> the stop's beat)."""
        for sb, st, d in self.stops:
            if st <= T < st + d:
                return sb
        k = max(i for i, s in enumerate(self.seg) if s[1] <= T + 1e-12)
        b, t, bpm = self.seg[k]
        return b + (T - t) * bpm / 60.

    def bpm_at(self, x):
        k = max(i for i, s in enumerate(self.seg) if s[0] <= x + 1e-12)
        return self.seg[k][2]


def build_map(main_bpm, c0, changes=(), stops=(), note_times=(), min_stop_s=0.04, margin_s=0.005):
    """main_bpm / c0: the musical grid's BPM and chart beat of audio time 0 (bms_writer.Grid.c0).
    changes: [(audio_t, bpm)]; stops: [(audio_t, seconds)]; note_times: audio times of note objects (heads, taps,
    tails). A STOP is cut short so that no note falls strictly inside it (dropped if shorter than min_stop_s).
    Events are placed one by one at the beat the map so far gives for their time, snapped to 1/EVENT_GRID beat;
    -> (TempoMap, report)."""
    nt = np.sort(np.asarray(note_times, float))
    spec = [(float(t), "bpm", float(v)) for t, v in changes] + [(float(t), "stop", float(d)) for t, d in stops]
    spec.sort(key=lambda e: (e[0], e[1] == "stop"))
    rep = {"bpm_changes": 0, "stops": 0, "stops_trimmed": 0, "stops_dropped": 0, "events_merged": 0}
    ev = []
    for t, kind, v in spec:
        if t <= 0:
            continue
        tm = TempoMap(main_bpm, ev)
        T = t + tm.time_of_beat(c0)
        x = tm.beat_of_time(T)
        x = math.ceil(x * EVENT_GRID - 1e-9) / EVENT_GRID   # never before the wanted time
        if x <= c0:
            continue
        if kind == "stop":
            ta = tm.time_of_beat(x) - tm.time_of_beat(c0)  # audio time where the stop starts after snapping
            inside = nt[(nt > ta + 1e-6) & (nt < ta + v)]
            if len(inside):
                v = float(inside[0] - ta - margin_s)
                rep["stops_trimmed"] += 1
            if v < min_stop_s:
                rep["stops_dropped"] += 1
                continue
            s48 = int(math.floor(v * tm.bpm_at(x) / 60. * 48 + 1e-9))   # round down: never runs into the next note
            if s48 < 1:
                rep["stops_dropped"] += 1
                continue
            new = (x, None, s48)
            rep["stops"] += 1
        else:
            new = (x, v, 0)
            rep["bpm_changes"] += 1
        if ev and abs(ev[-1][0] - x) < 1e-9:     # same beat: one event (BPM change applies before the stop)
            ob, obpm, os48 = ev.pop()
            new = (x, new[1] if new[1] else obpm, max(os48, new[2]))
            rep["events_merged"] += 1
        ev.append(new)
    return TempoMap(main_bpm, ev), rep

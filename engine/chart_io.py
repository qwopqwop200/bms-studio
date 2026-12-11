"""Canvas (10 ms x 16 lanes, edge ids) -> note events -> BMS text. numpy only, no model code.

Edges (before, after, bits; tap=1, head=2, tail=4):
  0 idle, 1 tap, 2 LN head, 3 hold, 4 LN tail, 5 tail + tap, 6 tail + new head, 7 head + tail.
Edge 7 (a zero-length LN) is written as a tap. An LN still open at the end of the decoded span is closed on its last
frame (or turned into a tap if that would make it zero-length).

Timing: chart beat c(t) = (t - offset) * bpm / 60 + 4K, K = ceil(offset_beats / 4) with offset reduced modulo one 4/4
bar, so grid line 0 of a bar is offset + k * bar in audio time. The BGM (#WAV01, channel 01) is placed at
c0 = c(0) (inside bar 0, on a fine 1/9600 grid) so that  parsed note time - BGM time = canvas time  (+- quantization).
Notes are snapped to a 1/grid (default 192) per bar; within a lane positions are made strictly increasing (tail <
tap < head when they share a frame), pushing a colliding event one slot later (counted + its extra error recorded).

Gimmicks (optional): write_bms(..., changes=[(t, bpm)], stops=[(t, s)]) adds tempo-gimmick BPM changes (#BPMxx +
channel 08) and STOPs (#STOPxx + channel 09). Notes still snap to the musical grid above in audio time; the scroll map
(scroll_map.TempoMap) only moves them to the chart beat that plays at that time, on the finest bar resolution needed
(<= 0.5 ms). STOPs are cut short so no note starts inside one.
"""
import math

import numpy as np

EDGES = ((0, 0, 0), (0, 0, 1), (0, 1, 2), (1, 1, 0), (1, 0, 4), (1, 0, 5), (1, 1, 6), (0, 0, 6))
DIGIT = ["1", "2", "3", "4", "5", "8", "9", "6"]
BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NOTE_ID = "ZZ"  # key objects: an id with no #WAV definition (never 01 = the song)
BGM_ID = "01"
BGM_RES = 9600


def canvas_to_events(canvas, mode, upto=None):
    """-> events [(frame, lane, kind)] kind 0 tap / 1 head / 2 tail (sorted, tail < tap < head inside a frame),
    stats. SP: lanes 0..7 only (8..15 are copies). Only frames < upto are used."""
    canvas = np.asarray(canvas)
    T = len(canvas) if upto is None else min(len(canvas), int(upto))
    lanes = 8 if mode == "SP" else 16
    ev, st = [], {"edge7_as_tap": 0, "open_ln_closed": 0, "open_ln_to_tap": 0, "illegal_edges": 0}

    def close(lane, t, head):  # end an open LN at frame t (or make it a tap if zero length)
        if t > head:
            ev.append((t, lane, 2))
        else:
            ev.remove((head, lane, 1))
            ev.append((head, lane, 0))
            st["open_ln_to_tap"] += 1

    for lane in range(lanes):
        state, head = 0, None
        col = canvas[:T, lane]
        for t in np.flatnonzero(col != 0).tolist():
            e = int(col[t])
            before, after, bits = EDGES[e]
            if before != state:  # never inside a legal (fixed-prefix) decode; repair conservatively
                st["illegal_edges"] += 1
                if state == 1:  # hold not continued: close it here, then read the edge as starting idle
                    close(lane, t, head)
                    state = 0
                    if e == 3:
                        continue
                bits &= ~4  # a tail without a head
                after = after if before == 0 else (1 if bits & 2 else 0)
            if e == 7:
                ev.append((t, lane, 0))
                st["edge7_as_tap"] += 1
            else:
                if bits & 4:
                    ev.append((t, lane, 2))
                if bits & 1:
                    ev.append((t, lane, 0))
                if bits & 2:
                    ev.append((t, lane, 1))
                    head = t
            state = after
        if state == 1:
            close(lane, T - 1, head)
            if T - 1 > head:
                st["open_ln_closed"] += 1
    order = {2: 0, 0: 1, 1: 2}
    ev.sort(key=lambda x: (x[0], x[1], order[x[2]]))
    return ev, st


def note_counts(events):
    taps = sum(k == 0 for _, _, k in events)
    lns = sum(k == 1 for _, _, k in events)
    return {"taps": taps, "long_notes": lns, "notes_total": taps + lns}


MUSIC_DIVS = (1, 2, 4, 3, 6, 8, 12, 16, 24, 48)
MUSIC_TOL_S = .006


def music_slot(x, bpm):
    """chart beat x -> 1/48-beat slot on the coarsest musical division within MUSIC_TOL_S (s) at this bpm"""
    for d in MUSIC_DIVS:
        q = round(x * d) / d
        if abs(q - x) * 60. / bpm <= MUSIC_TOL_S:
            return int(round(q * 48))
    return int(round(x * 48))


class Grid:
    def __init__(self, bpm, offset_s, grid=192):
        self.bpm, self.grid = float(bpm), int(grid)
        bar = 240. / self.bpm
        self.offset_s = offset_s % bar
        ob = self.offset_s * self.bpm / 60.
        self.K = math.ceil(ob / 4 - 1e-9)
        self.c0 = 4 * self.K - ob  # chart beat of audio time 0, in [0, 4)
        self.per_beat = self.grid / 4

    def beat(self, t):
        return (t - self.offset_s) * self.bpm / 60. + 4 * self.K

    def slot(self, t):
        return int(round(self.beat(t) * self.per_beat))

    def slot_time(self, s):  # audio time of a slot
        return (s / self.per_beat - 4 * self.K) * 60. / self.bpm + self.offset_s


def quantize(events, grid):
    """events (frame, lane, kind) -> objects (slot, lane, kind, t_audio, err_s) with strictly increasing slots per
    lane; stats: max/mean |error| (ms), shifted count."""
    last = {}
    out, shifted = [], 0
    for f, lane, kind in events:
        t = f / 100.
        s = grid.slot(t)
        if lane in last and s <= last[lane]:
            s = last[lane] + 1
            shifted += 1
        last[lane] = s
        err = grid.slot_time(s) - t
        out.append((s, lane, kind, t, err))
    errs = np.abs([o[4] for o in out]) * 1000 if out else np.zeros(1)
    return out, {"max_quant_error_ms": float(errs.max()), "mean_quant_error_ms": float(errs.mean()),
                 "collision_shifts": shifted, "grid_per_bar": grid.grid,
                 "half_slot_ms": 0.5 * 240. / grid.bpm / grid.grid * 1000}


def _bar_lines(bar, ch, positions, res):
    """positions: {slot_in_bar: id} -> '#BBBCC:...' with the shortest equivalent resolution."""
    g = res
    for p in positions:
        g = math.gcd(g, p)
    n = res // g
    cells = ["00"] * n
    for p, oid in positions.items():
        cells[p // g] = oid
    return f"#{bar:03d}{ch}:{''.join(cells)}"


def total_value(n):
    return round(max(100., 7.605 * n / (0.01 * n + 6.5)), 2) if n else 100.


def _res_for(beats_in_bar, tm, bar):
    """Coarsest bar resolution that puts every beat (in [0, 4)) within 0.5 ms of its exact time."""
    for res in (192, 384, 768, 960, 1920, 3840, BGM_RES, 19200, 38400):
        ok = True
        for x in beats_in_bar:
            q = round(x / 4 * res) / res * 4
            if abs(tm.time_of_beat(bar * 4 + q) - tm.time_of_beat(bar * 4 + x)) > 5e-4:
                ok = False
                break
        if ok:
            return res
    return 38400


def write_bms(path, events, mode, bpm, offset_s, audio_name, title="", artist="", lnmode=1, grid=192,
              playlevel="", genre="", comment=None, changes=(), stops=(), music_changes=None, note_ids=None, wav_defs=(),
              media=None):
    """Write the BMS; returns (report dict, objects). changes / stops: tempo gimmicks in audio time (see module doc).
    music_changes: [(t, bpm)] musical tempo changes (tempo.bms_tempo; [] = constant tempo), also listed in changes. If given,
    notes snap musically on that map: the coarsest of 1, 1/2, 1/4, 1/3, 1/6, 1/8, ... 1/48 beat within MUSIC_TOL_S (10 ms frames
    jitter +-5 ms, more than a 1/48 slot above ~180 BPM), instead of the nearest 1/192-bar slot of the main-BPM grid.
    note_ids (keysounds): one 2-char base36 #WAV id per event (aligned with `events`; LN tails normally repeat the
    head's id); wav_defs: [(id, filename)] written as #WAVxx. audio_name then is the BGM stem (keysounds removed)."""
    g = Grid(bpm, offset_s, grid)
    objs, qstats = quantize(events, g)
    snap_t = [g.slot_time(o[0]) for o in objs]
    if music_changes is not None:
        import scroll_map as GT
        mm, _ = GT.build_map(g.bpm, g.c0, music_changes, (), ())
        T0m, last, snap_t = mm.time_of_beat(g.c0), {}, []
        for i, (s, lane, kind, t, err) in enumerate(objs):
            q = music_slot(mm.beat_of_time(t + T0m), mm.bpm_at(mm.beat_of_time(t + T0m)))
            if lane in last and q <= last[lane]:
                q = last[lane] + 1
            last[lane] = q
            ta = mm.time_of_beat(q / 48.) - T0m
            snap_t.append(ta)
            objs[i] = (int(round(q * g.per_beat / 48)), lane, kind, t, ta - t)   # slot on the main grid (used when no events)
        errs = np.abs([o[4] for o in objs]) * 1000 if objs else np.zeros(1)
        qstats.update(max_quant_error_ms=float(errs.max()), mean_quant_error_ms=float(errs.mean()), music_grid=True)
    counts = note_counts(events)
    tm = None
    if changes or stops:
        import scroll_map as GT
        tm, grep_ = GT.build_map(g.bpm, g.c0, changes, stops, snap_t)
        if not tm.events:
            tm = None
    lines = [
        "*---------------------- HEADER FIELD",
        "",
        f"#PLAYER {1 if mode == 'SP' else 3}",
        f"#GENRE {genre}",
        f"#TITLE {title}",
        f"#ARTIST {artist}",
        f"#BPM {g.bpm:.10g}",
        f"#PLAYLEVEL {playlevel}",
        "#RANK 2",
        f"#TOTAL {total_value(counts['notes_total'])}",
        "#LNTYPE 1",
        f"#LNMODE {int(lnmode)}",
        "",
        f"#WAV{BGM_ID} {audio_name}",
        *[f"#WAV{i} {fn}" for i, fn in wav_defs],
        "",
    ]
    bpm_ids, stop_ids = {}, {}
    if tm is not None:
        for _, nb, s48 in tm.events:
            if nb and nb not in bpm_ids:
                bpm_ids[nb] = BASE36[(len(bpm_ids) + 1) // 36] + BASE36[(len(bpm_ids) + 1) % 36]
                lines.insert(-1, f"#BPM{bpm_ids[nb]} {nb:.10g}")
            if s48 and s48 not in stop_ids:
                stop_ids[s48] = BASE36[(len(stop_ids) + 1) // 36] + BASE36[(len(stop_ids) + 1) % 36]
                lines.insert(-1, f"#STOP{stop_ids[s48]} {s48}")
    if comment:
        lines[1:1] = [f"*{c}" for c in comment]
    media = media or {}   # {"bga": file, "stagefile": file, "banner": file, "backbmp": file, "subtitle": str}
    for key, tag in (("stagefile", "#STAGEFILE"), ("banner", "#BANNER"), ("backbmp", "#BACKBMP"), ("subtitle", "#SUBTITLE")):
        if media.get(key):
            lines.append(f"{tag} {media[key]}")
    if media.get("bga"):
        lines.append(f"#BMP01 {media['bga']}")
    lines += ["*---------------------- MAIN DATA FIELD", ""]
    data = {}  # (bar, channel, res) -> {pos: id}
    # BGM at chart beat c0 (bar 0)
    for bres in (192, 384, 768, 960, 1920, 3840, BGM_RES):  # coarsest bar resolution within 0.5 ms
        bgm_slot = int(round(g.c0 / 4 * bres))
        bgm_err = (bgm_slot / bres * 4 - g.c0) * 60 / g.bpm
        if abs(bgm_err) < 5e-4:
            break
    bgm_bar, bgm_pos = divmod(bgm_slot, bres)
    data.setdefault((bgm_bar, "01", bres), {})[bgm_pos] = BGM_ID
    if media.get("bga"):   # BGA video starts with the BGM (same source clip)
        data.setdefault((bgm_bar, "04", bres), {})[bgm_pos] = "01"
    if tm is not None:   # gimmick scroll: notes at the chart beat that plays at their snapped audio time
        T0 = tm.time_of_beat(g.c0)
        nbeat = [tm.beat_of_time(ts + T0) for ts in snap_t]
        for b_, nb, s48 in tm.events:
            bar_, x = divmod(b_, 4)
            if nb:
                data.setdefault((int(bar_), "08", None), {})[x] = bpm_ids[nb]
            if s48:
                data.setdefault((int(bar_), "09", None), {})[x] = stop_ids[s48]
        for oi, ((s, lane, kind, t, err), xb) in enumerate(zip(objs, nbeat)):
            bar_, x = divmod(xb, 4)
            side = "2" if lane >= 8 else "1"
            ch = (side if kind == 0 else ("6" if lane >= 8 else "5")) + DIGIT[lane % 8]
            data.setdefault((int(bar_), ch, None), {})[x] = note_ids[oi] if note_ids is not None else NOTE_ID
        fixed, spill = {}, []
        for (bar_, ch, res), cell in data.items():
            if res is not None:
                fixed[(bar_, ch, res)] = cell
                continue
            r = _res_for(list(cell), tm, bar_)
            cc = fixed.setdefault((bar_, ch, r), {})
            for x, oid in sorted(cell.items()):
                p = int(round(x / 4 * r))
                if p >= r:              # rounds onto the next bar line
                    spill.append((bar_ + 1, ch, oid))
                    continue
                while p in cc:          # two objects rounded onto one cell (never for legal note spacing)
                    p += 1
                cc[p] = oid
        for bar_, ch, oid in spill:
            key = next((k for k in fixed if k[0] == bar_ and k[1] == ch), (bar_, ch, 192))
            fixed.setdefault(key, {})
            assert 0 not in fixed[key], ("bar-line collision", bar_, ch)
            fixed[key][0] = oid
        data = {k: v for k, v in fixed.items() if v}
    for oi, (s, lane, kind, t, err) in enumerate(objs if tm is None else ()):
        bar, pos = divmod(s, grid)
        side = "2" if lane >= 8 else "1"
        digit = DIGIT[lane % 8]
        if kind == 0:
            ch = side + digit
        else:
            ch = ("6" if lane >= 8 else "5") + digit
        cell = data.setdefault((bar, ch, grid), {})
        assert pos not in cell, (bar, ch, pos)
        cell[pos] = note_ids[oi] if note_ids is not None else NOTE_ID
    for (bar, ch, res) in sorted(data):
        lines.append(_bar_lines(bar, ch, data[(bar, ch, res)], res))
    text = "\r\n".join(lines) + "\r\n"
    try:
        raw = text.encode("shift_jis")
        enc = "shift_jis"
    except UnicodeEncodeError:
        raw = text.encode("utf-8")
        enc = "utf-8"
    with open(path, "wb") as f:
        f.write(raw)
    rep = {**counts, **qstats, "bpm": g.bpm, "offset_ms": g.offset_s * 1000, "bgm_time_s": g.c0 * 60 / g.bpm,
           "bgm_bar": bgm_bar, "bgm_pos_error_ms": abs(bgm_err) * 1000, "encoding": enc,
           "total": total_value(counts["notes_total"]),
           "bars": max(k[0] for k in data) + 1}
    if tm is not None:
        rep["gimmick"] = {**grep_, "bpm_values": sorted(bpm_ids), "stop_values": sorted(stop_ids)}
    return rep, objs

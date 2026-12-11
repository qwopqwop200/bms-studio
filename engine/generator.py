"""Chart generator: audio encoder, beat head and tempo-change head on torch (MPS), the autoregressive chart decoder on
MLX (chart_mlx). Models are loaded once (Generator) and reused for every song / difficulty.

Pipeline per chart:
  encode audio -> beat head -> tempo map -> condition rows for best-of level offsets -> MLX decode (all candidates as
  one batch) -> measured level / tags / stat distance / pattern divergence pick (+ adaptive 2nd pass, segment
  stitching) -> LN / jack / scratch / chord fixes -> tempo refit -> tempo gimmicks (+ STOP option) -> events for the
  BMS writer.
"""
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# decode rules read by chart_mlx.ChartMLX.decode (environment overrides win)
DEC_ENV = dict(DEC_JACK_SP="6", DEC_JACK_DP="9", DEC_TRANS=str(DATA / "decode_transitions.json"), DEC_TRANS_W="0",
               DEC_STAIR="0.7", DEC_STAIR_DP="1.0", DEC_STAIR_F_DP="60", DEC_SKIP2_DP="0.45", DEC_SKIP2_F="16")
for _k, _v in DEC_ENV.items():
    os.environ.setdefault(_k, _v)

TAG_ARGS = {"chord": "chord", "scratch": "scratch", "charge": "hold", "peak": "peak"}
NAMED_U = {"lo": .15, "low": .15, "mid": .5, "hi": .85, "high": .85}
ALL_TAGS = ("hold", "chord", "scratch", "burst", "tempo", "peak")
BEST_OF = {"SP": [-3, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12],
           "DP": [-6, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 2, 3, 4, 5]}


def parse_u(v):
    if v is None or v == "" or v == "off":
        return None
    v = str(v).strip().lower()
    if v in NAMED_U:
        return NAMED_U[v]
    return float(v)


def synth_chart(mode, bpm0, offset_s, changes, beat_fn):
    timing = [dict(time_us=0, beat=float(beat_fn(0.)), bpm=float(bpm0), stop_us=0, scroll=1.)]
    for t, b in changes:
        if t > 0:
            timing.append(dict(time_us=int(round(t * 1e6)), beat=float(beat_fn(t)), bpm=float(b), stop_us=0, scroll=1.))
    return dict(mode=mode, notes=[], timing=timing, duration_us=0, schema_version="events/v1",
                metadata=dict(title="", artist="", playlevel=None, total=None, judgerank=2.0, hold_count=0, tap_count=0, path=""))


class Generator:
    def __init__(self, log=print, dev="mps", progress=None):
        t0 = time.time()
        self.log = log
        import hub
        self.bundle = hub.model_path("bms_chart.safetensors", progress)
        if progress:
            progress(None, None)                      # download / check done: back to a plain "loading" line
        t0 = time.time()
        import torch
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import audio
        import chart_io
        import gimmicks
        import models
        import pick
        import postprocess
        import tables
        import tempo
        from style import style_cond as SC
        d = models.load(str(self.bundle), dev)
        self.SC, self.style = SC, SC.StyleCond()
        self.torch, self.A, self.TB, self.PP, self.PK = torch, audio, tables, postprocess, pick
        self.TM, self.W, self.SX, self.MD = tempo, chart_io, gimmicks, models
        self.encode_fn, self.fv = d["encode"], d["fv"]
        self.beat_head, self.sof_head = d["beat_head"], d["sof_head"]
        import chart_mlx
        self.CAL, self.TCAL = d["cal"], d["tcal"]
        self.dec = chart_mlx.ChartMLX(str(self.bundle), prefix="mlx.")
        self.dev = dev
        self.log(f"models loaded in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------ audio
    def encode(self, audio, max_seconds=300.):
        """audio file -> shared song analysis (encoder memory, heads input, beat probs, tempo, mel)."""
        torch, A = self.torch, self.A
        import soundfile as sf
        t0 = time.time()
        info = sf.info(str(audio))
        frames = int(info.frames * 100 // info.samplerate)
        T = int(max(400, min(frames, max_seconds * 100, 30000)))
        wave_np, valid = A.read_wave(str(audio), 0, T)
        M = -(-T // 4)
        wave = np.zeros((1, M * A.HOP), np.float32)
        wave[0, :len(wave_np)] = wave_np
        from third_party.sheetsage2_refined import encoder as enc_mod
        states = self.fv["states"]
        with torch.no_grad():
            mem = self.encode_fn(torch.from_numpy(wave), M, 1).float()
            w = torch.from_numpy(np.asarray(wave_np[:valid], np.float32)[None]).to(self.dev)
            mel_ = states.frontend(w)
            hidden = states.stages(mel_.to(states.stages[0].layers[0].depthwise.weight.dtype))
            rot = enc_mod.rotary_tables(hidden.shape[1], states.config.width // states.config.heads, states.config.rope_base,
                                        hidden.device, hidden.dtype)
            vals = [hidden]
            for layer in states.layers:
                hidden = layer(hidden, rot)
                vals.append(hidden)
            beat_p = torch.sigmoid(self.beat_head(vals, chunk=(1500, 375))["beat"][0].float()).cpu().numpy()
        bpm0, off, mchanges, beat_fn = self.TM.bms_tempo(beat_p)
        mel = A.mel_frames(wave_np, T)
        song = dict(audio=str(audio), T=T, frames=frames, mem=mem[0].cpu().numpy(), vals=vals, beat_p=beat_p,
                    tempo=(bpm0, off, mchanges, beat_fn), mel=mel, wave=wave_np)
        song["mlx"] = self.dec.prepare_song(song["mem"], mel.astype(np.float32), T)
        self.log(f"audio {frames / 100:.1f}s (charting {T / 100:.1f}s), tempo {bpm0} BPM, {len(mchanges)} changes "
                 f"[{time.time() - t0:.1f}s]")
        return song

    # ------------------------------------------------------------------ charts (batched)
    def chart(self, song, mode, progress=None, **kw):
        return self.charts(song, [dict(kw, mode=mode)], progress)[0]

    def charts(self, song, reqs, progress=None):
        """Several charts of one song (levels / play styles / tags) in lockstep: every best-of pass of every request is
        decoded as ONE MLX batch (the song encoding, cross-attention K/V and sound memory are shared; per-frame cost grows
        far slower than the row count), then each request scores / stitches / fixes its own candidates."""
        n = len(reqs)
        gens, pending, results = [], {}, [None] * n
        for i, r in enumerate(reqs):
            sc = (lambda i_: (lambda label, f: progress("scoring", (i_ + f) / n)) if progress else None)(i)
            g = self._chart_gen(song, progress=sc, **r)
            gens.append(g)
            try:
                pending[i] = next(g)
            except StopIteration as e:
                results[i] = e.value
        npass = 0
        while pending:
            npass += 1
            idx = sorted(pending)
            rows = np.concatenate([pending[i][0] for i in idx])
            sp = np.concatenate([pending[i][1] for i in idx])
            nz = np.concatenate([pending[i][2] for i in idx])
            noln = np.concatenate([pending[i][3] for i in idx])
            ln_min = pending[idx[0]][4]
            label = "decode" if npass == 1 else "decode 2nd pass"
            t0 = time.time()
            cv = self.dec.decode(song["mlx"], rows, sp, nz, noln, ln_min=ln_min,
                                 progress=(lambda d, n_: progress(label, d / n_)) if progress else None)
            self.log(f"{label}: decoded {len(rows)} rows ({len(idx)} charts) x {song['T']} frames in {time.time() - t0:.1f}s")
            del nz
            o = 0
            for i in idx:
                k = len(pending[i][0])
                part, o = cv[o:o + k], o + k
                try:
                    pending[i] = gens[i].send(part)
                except StopIteration as e:
                    results[i] = e.value
                    del pending[i]
        return results

    def _chart_gen(self, song, mode, level=None, difficulty=None, chord=None, scratch=None, charge=None, peak=None,
              cn="auto", soflan="off", soflan_strength=0.75, soflan_thr=0.5, stops=True, seed=0, seg_windows=3,
              adapt=1.5, adapt_step=1.5, ln_min=3, w_pjs=1., w_sd=.2, jack_slack=1.5, scr_slack=1.5, chord_q=.995,
              progress=None, playlevel=None):
        """-> dict(events, tempo/gimmicks, report) ready for the BMS writer."""
        torch, SC, PK, PP, W = self.torch, self.SC, self.PK, self.PP, self.W
        t_start = time.time()
        T = song["T"]
        rng = np.random.default_rng(seed)
        rep = {"mode": mode}
        if level:
            want_level, table, _ = self.TB.level_to_score(level, mode)
            rep["table"] = table
        else:
            want_level = float(difficulty)
        want_u = {"chord": parse_u(chord), "scratch": parse_u(scratch), "hold": parse_u(charge), "peak": parse_u(peak)}
        cn_on = (cn == "on") or (cn == "auto" and want_u["hold"] is not None)
        if not cn_on:
            want_u["hold"] = None
        sof = str(soflan).lower()
        sof_u = None if sof in ("off", "auto") else parse_u(sof)
        rep.update(want_level=want_level, want_u=want_u, cn=cn_on, soflan=soflan, stops=bool(stops))
        bpm0, off, mchanges, beat_fn = song["tempo"]
        chart = synth_chart(mode, bpm0, off, mchanges, beat_fn)
        base = np.zeros(29, np.float32)
        base[1], base[2] = (1., 0.) if mode == "SP" else (0., 1.)
        if mode == "DP":
            base[13], base[26] = .522, 1.
        spec = {t: False for t in ALL_TAGS}
        u0 = {t: 0. for t in ALL_TAGS}
        for t in ("chord", "scratch", "hold"):
            if want_u[t] is not None:
                spec[t], u0[t] = True, want_u[t]
        if sof_u is not None:
            spec["tempo"], u0["tempo"] = True, sof_u
        present = {t: False for t in ALL_TAGS}
        present["hold"], present["tempo"] = cn_on, sof_u is not None
        req = dict(level=want_level, u=u0, present=present)
        fed_u = dict(u0)
        for t, c in self.TCAL.get(mode, {}).items():
            if spec.get(t):
                fed_u[t] = float(np.interp(fed_u[t], c["want"], c["feed"]))
        fed_level = self.TB.feed_level(self.CAL, mode, want_level)
        sp = mode == "SP"
        chart["metadata"]["total"] = None

        def score(cvj):
            try:
                notes = SC.canvas_notes(cvj, mode, 0)
                chart["metadata"]["total"] = W.total_value(len(notes))
                q = self.style.measure(chart, mode, notes, 0, T, want_level)
            except Exception as e:  # noqa: BLE001
                notes, q = [], {"level": None, "u": {}, "error": repr(e)}
            if q["level"] is None or len(notes) < 10 or q["level"] == want_level:
                bad = 1e9
            else:
                ue = [abs(q["u"][t] - want_u[t]) for t in ("chord", "scratch", "hold", "peak")
                      if want_u[t] is not None and q["u"].get(t) is not None]
                bad = abs(q["level"] - want_level) / 3 + (float(np.mean(ue)) if ue else 0.)
            sdv = pjv = None
            if bad < 1e8 and w_sd > 0:
                sdv = PK.sd(notes, mode, want_level, T / 100.); bad += w_sd * sdv
            if bad < 1e8 and w_pjs > 0:
                pjv = PK.pjs(cvj, mode, want_level); bad += w_pjs * pjv
            return dict(bad=bad, sd=sdv, pjs=pjv, level=q["level"],
                        u={k: (round(v, 3) if v is not None else None) for k, v in q.get("u", {}).items()}, canvas=cvj)

        def run(offsets, label):
            rows = [SC.StyleCond.encode(base, dict(req, level=fed_level + o, u=fed_u), spec) for o in offsets]
            R_ = len(rows)
            u = rng.random((R_, T, 16, 4), dtype=np.float32).clip(1e-9, 1 - 1e-9)
            nz = -np.log(-np.log(u))
            cv = yield (np.stack(rows), np.full(R_, sp), nz, np.full(R_, not cn_on), ln_min)
            scored = []
            for j in range(R_):
                scored.append(score(cv[j]))
                if progress:
                    progress(label + " · scoring", (j + 1) / R_)
            return [dict(s_, offset=o_) for s_, o_ in zip(scored, offsets)]

        offs = [float(x) for x in BEST_OF[mode]]
        cands = yield from run(offs, "decode")
        ml = [c["level"] for c in cands if c["level"] is not None]
        if adapt >= 0 and ml and (min(ml) > want_level + adapt or max(ml) < want_level - adapt):
            lo_side = min(ml) > want_level + adapt
            new = [(min(offs) - adapt_step * (i + 1)) if lo_side else (max(offs) + adapt_step * (i + 1)) for i in range(len(offs))]
            cands += yield from run(new, "decode 2nd pass")
            rep["adaptive_pass"] = True
        best = min(cands, key=lambda c: c["bad"])
        if seg_windows > 1:
            st_cvs, rep["seg_stitch"] = PP.stitch(cands, lambda cv_: SC.canvas_notes(cv_, mode, 0),
                                              lambda ns, d: PK.sd(ns, mode, want_level, d), want_level, T,
                                              W=seg_windows, best=best)
            rep["seg_stitch"]["best_bad"] = best["bad"]
            for v, st_cv in zip(rep["seg_stitch"].get("variants", []), st_cvs):
                st = dict(score(st_cv), offset="stitch"); v.update(bad=st["bad"], level=st["level"])
                if st["bad"] < best["bad"]:
                    best = st; rep["seg_stitch"]["used"] = v["assign"]
            if best["offset"] == "stitch":
                cands.append(best)
        rep["candidates"] = [{k: v for k, v in c.items() if k != "canvas"} for c in cands]
        rep["picked"] = {k: v for k, v in best.items() if k != "canvas"}
        self.log(f"best-of {len(cands)}: offset {best['offset']} -> level {best['level']}")
        canvas = PP.fix_short_ln(best["canvas"], ln_min)
        if jack_slack > 0:
            c16, rep["jack_fix"] = PP.fix_jacks(canvas[:, :16], mode, want_level, slack=jack_slack, seed=seed)
            canvas = canvas.copy(); canvas[:, :16] = c16
        if scr_slack > 0:
            c16, rep["scratch_repeats"] = PP.fix_scratch_repeats(canvas[:, :16], mode, want_level, slack=scr_slack, seed=seed)
            canvas = canvas.copy(); canvas[:, :16] = c16
        if chord_q < 1:
            c16, rep["chord_cap"] = PP.chord_cap(canvas[:, :16], mode, want_level, q=chord_q, seed=seed)
            canvas = canvas.copy(); canvas[:, :16] = c16
        # tempo refit + tempo gimmicks
        events, est = W.canvas_to_events(canvas, mode, upto=T)
        tn = np.unique([f for f, _, k in events if k in (0, 1)]) / 100.
        bpm0, off, mchanges, beat_fn2 = self.TM.bms_tempo(song["beat_p"], notes_t=tn)
        gch, gst = [], []
        if sof != "off" and self.sof_head is not None and soflan_strength > 0:
            c_sof = SC.StyleCond.encode(base, dict(req, u=u0), spec)
            x = torch.from_numpy(np.asarray(c_sof, np.float32)[list(self.MD.SOFLAN_COND_IDX)])[None, None].to(self.dev)
            with torch.no_grad():
                vals = song["vals"]
                ho = self.sof_head(vals, chunk=(1500, 375), extra=x.expand(1, vals[0].shape[1], -1))
            pc = torch.sigmoid(ho["beat"][0].float()).cpu().numpy()
            ps = torch.sigmoid(ho["downbeat"][0].float()).cpu().numpy()
            n_ev = None if sof_u is None else self.SX.n_for_request(sof_u, mode, T / 6000.)
            # requested amount: about one STOP per three speed changes, at the head's strongest STOP spots (its
            # STOP output rarely crosses the 0.5 threshold, so the threshold alone places almost none)
            n_st = None if (n_ev is None or not stops) else max(1, int(round(n_ev / 3)))
            gch, gst = self.SX.gimmicks(pc, ps, bpm0, mchanges, strength=soflan_strength, thr=soflan_thr,
                                        stop_thr=soflan_thr if stops else 1e9, end_s=T / 100, beat_fn=beat_fn2,
                                        n_events=n_ev, n_stops=n_st)
            if not stops:
                gst = []
            rep["soflan_head"] = {"expected_changes": float(pc.sum()), "expected_stops": float(ps.sum()),
                                  "gimmick_changes": len(gch), "stops": len(gst)}
        rep["tempo"] = {"bpm": bpm0, "offset_s": off, "musical_changes": len(mchanges)}
        mt = [t for t, _ in mchanges]
        changes = sorted(list(mchanges) + [(t, b) for t, b in gch if all(abs(t - x) > 1e-3 for x in mt)])
        rep["timing_s"] = time.time() - t_start
        playlevel = playlevel or (level or f"{want_level:.0f}").upper()
        return dict(mode=mode, events=[tuple(map(int, e)) for e in events], bpm=bpm0, offset_s=off, changes=changes,
                    stops=[tuple(x) for x in gst], music_changes=list(mchanges), playlevel=playlevel, report=rep,
                    canvas=canvas)

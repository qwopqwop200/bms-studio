"""Autoregressive chart decoder in MLX (Apple GPU): 10 ms frames x 16 lanes of edge ids, conditioned on the encoder
memory, the sound memory and a 29-value condition vector per row.

Frame by frame with carried state (KV caches for the Transformer decoder self-attention and the chunk-level main
transformer, Mamba-2 conv/SSM states), plus de-duplication of everything that only depends on the song (all rows of one
call decode the SAME audio):
  * enc_f / frame_f (audio adapters + lookahead conv): one [T, 256] array, not one per row
  * cross-attention K/V of the encoder memory: one [1, H, M, hd] per layer; the k boundary rows of a frame attend to it
    as k queries of ONE attention call (memory K/V read once per frame, not once per row)
  * decoder prefix pass (4 prompt tokens): computed once, broadcast to the rows' self-attention caches
  * sound memory: cosine similarities of frame t's snapshot to the last 3000 frames computed once per frame (shared),
    only the per-row onset mask / softmax / lane mix is per row
Per frame: part A (embed -> Mamba encoder -> routing, compiled), one host sync (which rows open a chunk), part B
(Transformer decoder + main transformer step for those rows only, KV written in place), part C (dechunk EMA -> Mamba decoder -> head -> sound
memory -> decode rule incl. lane-by-lane AR, compiled).
"""
import json
import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import kernels as K

WINDOW = 3000          # sound memory: frames looked back
BETA = 10.             # sound memory: softmax sharpness of the similarities
ON_E = np.array([0, 1, 1, 0, 0, 1, 1, 1], np.float32)
ONSET = np.array([False, True, True, False, False, True, True, True])
HEADBAN = np.array([[False, False, True, True], [False, False, False, True]])


def _ln(x, w, b, eps=1e-5):
    return mx.fast.layer_norm(x, w, b, eps)


def _rms(x, w, eps=1e-5):
    return mx.fast.rms_norm(x, w, eps)


class ChartMLX:
    def __init__(self, path, dtype=mx.float32, fused=True, prefix=""):
        """path: chart_dec.safetensors (prefix "") or the single bundle file (prefix "mlx.", meta in "mlx_meta")."""
        raw, md = mx.load(path, return_metadata=True)
        self.meta = json.loads(md["mlx_meta"] if prefix else md["meta"])
        self.dt = dtype
        self.W = {}
        for k, v in raw.items():
            if k.startswith(prefix):
                self.W[k[len(prefix):]] = v
        del raw
        self.H = self.meta["heads"]
        self.Hm = self.meta["main_heads"]
        mb = self.meta["mamba"]
        self.di, self.n, self.h, self.hd = mb["di"], mb["n"], mb["h"], mb["hd"]
        self.limit = self.meta["max_tokens"] - 4
        self.time_start = self.meta["time_start"]
        self._lin = {}
        # pre-transposed linear weights in the compute dtype (bf16)
        for k in list(self.W):
            if k.endswith(".weight") and self.W[k].ndim == 2 and not any(s in k for s in ("embed", "embedding", ".e.weight", ".lane.weight", ".mirror", ".flip")):
                base = k[:-7]
                self._lin[base] = (self.W[k].T.astype(dtype), self.W.get(base + ".bias", None))
        mx.eval(list(self._lin.values()))
        self.tabs = {k[4:]: np.array(v).astype(np.int64 if k != "tab.LOG_PRIOR" else np.float32) for k, v in self.W.items() if k.startswith("tab.")}
        self.tabs["UNSEEN"] = self.tabs["UNSEEN"].astype(bool)
        self.GROUP = mx.array(self.tabs["GROUP"].astype(np.int32))
        self.AFTER = mx.array(self.tabs["AFTER"].astype(np.int32))
        self.LOG_PRIOR = mx.array(np.array(self.W["tab.LOG_PRIOR"]).astype(np.float32))
        self.UNSEEN = mx.array(self.tabs["UNSEEN"])
        self.ONSET = mx.array(ONSET)
        self.ONSETf = mx.array(ONSET.astype(np.float32))
        self.ON_E = mx.array(ON_E)
        self.HEADBAN = mx.array(HEADBAN)
        self.fused = fused
        if fused:
            self.KM = {st: [K.pack_mamba(self.W, st, i) for i in range(4)] for st in ("hn.encoder", "hn.decoder")}
            self.KL = K.pack_lar(self.W)

    # ------------------------------------------------------------ small ops
    def L(self, name, x):
        w, b = self._lin[name]
        y = x.astype(w.dtype) @ w
        if b is not None:
            y = y + b.astype(y.dtype)
        return y.astype(mx.float32)

    def emb(self, name, idx):
        return self.W[name + ".weight"][idx]

    def mamba(self, stack, x, conv, ssm):
        """stack 'hn.encoder' / 'hn.decoder'; x [R, 256]; conv list of [R, cdim, 4]; ssm list of [R, h, hd, n]."""
        W, R = self.W, x.shape[0]
        nconv, nssm = [], []
        if self.fused:
            for i in range(4):
                x, c, s_ = K.mamba_step(x, self.KM[stack][i], conv[i], ssm[i])
                nconv.append(c)
                nssm.append(s_)
            return _rms(x, W[f"{stack}.final.weight"]), nconv, nssm
        for i in range(4):
            p = f"{stack}.mixers.{i}"
            u = _rms(x, W[f"{stack}.norms.{i}.weight"])
            zxbcdt = self.L(p + ".in_proj", u)
            z, xBC, dt = zxbcdt[:, :self.di], zxbcdt[:, self.di:2 * self.di + 2 * self.n], zxbcdt[:, 2 * self.di + 2 * self.n:]
            cs = mx.concatenate((conv[i][..., 1:], xBC[..., None]), -1)
            nconv.append(cs)
            w = W[p + ".conv.weight"][:, 0]
            xBC = nn.silu((cs * w).sum(-1) + W[p + ".conv.bias"])
            xx, Bm, Cm = xBC[:, :self.di], xBC[:, self.di:self.di + self.n], xBC[:, self.di + self.n:]
            dt = nn.softplus(dt + W[p + ".dt_bias"])
            A = -mx.exp(W[p + ".A_log"])
            xx = xx.reshape(R, self.h, self.hd)
            S = ssm[i] * mx.exp(A * dt)[..., None, None] + (xx * dt[..., None])[..., None] * Bm[:, None, None, :]
            nssm.append(S)
            y = (S @ Cm[:, None, :, None])[..., 0]                       # R h hd
            y = y + xx * W[p + ".D"][:, None]
            y = y.reshape(R, self.di)
            x = x + self.L(p + ".out_proj", _rms(y * nn.silu(z), W[p + ".norm.weight"]))
        return _rms(x, W[f"{stack}.final.weight"]), nconv, nssm

    # ------------------------------------------------------------ per-song precompute
    def prepare_song(self, mem, mel, T):
        """mem [M, 512] encoder memory (np/mx), mel [T, 64] log-mel (sound memory) -> shared song arrays."""
        W = self.W
        mem = mx.array(np.asarray(mem, np.float32))
        M = -(-T // 4)
        mem = mem[:M]
        f = self.L("den.enc", mem)                                           # M 1024
        ahead = mx.pad(mem, ((0, self.meta["lookahead"]), (0, 0)))           # M+8 512
        lw = W["den.look.weight"]                                            # 1024 512 9
        look = mx.conv1d(ahead[None], lw.transpose(0, 2, 1))[0] + W["den.look.bias"]   # M 1024
        enc_f = (f + look).reshape(M * 4, -1)[:T]
        frame_f = self.L("den.frame", mem).reshape(M * 4, -1)[:T]
        # cross K/V per layer, shared by all rows [1, H, M, hd]
        hd = 512 // self.H
        split = lambda x: x.reshape(1, -1, self.H, hd).transpose(0, 2, 1, 3)
        ck, cv = [], []
        for li in range(6):
            p = f"dec.layers.{li}.cross_attn"
            ck.append(split(self.L(p + ".k", mem)).astype(self.dt))
            cv.append(split(self.L(p + ".v", mem)).astype(self.dt))
        # prefix pass (4 prompt tokens), identical for all rows
        pid = W["prefix_ids"].astype(mx.int32)
        pre = W["dec.token_embedding.weight"][pid] + W["dec.position_embedding.weight"][mx.arange(4) + 2]
        h = _ln(pre, W["dec.embedding_norm.weight"], W["dec.embedding_norm.bias"])[None]   # 1 4 512
        pk, pv = [], []
        causal = mx.triu(mx.full((4, 4), -mx.inf), 1)
        for li in range(6):
            p = f"dec.layers.{li}"
            q = split(self.L(p + ".self_attn.q", h))
            k = split(self.L(p + ".self_attn.k", h))
            v = split(self.L(p + ".self_attn.v", h))
            pk.append(k[0])
            pv.append(v[0])
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(hd), mask=causal)
            h = _ln(h + self.L(p + ".self_attn.out", a.transpose(0, 2, 1, 3).reshape(1, 4, -1)),
                    W[p + ".self_attn_norm.weight"], W[p + ".self_attn_norm.bias"])
            q = split(self.L(p + ".cross_attn.q", h))
            a = mx.fast.scaled_dot_product_attention(q.astype(self.dt), ck[li], cv[li], scale=1 / math.sqrt(hd)).astype(mx.float32)
            h = _ln(h + self.L(p + ".cross_attn.out", a.transpose(0, 2, 1, 3).reshape(1, 4, -1)),
                    W[p + ".cross_attn_norm.weight"], W[p + ".cross_attn_norm.bias"])
            y = nn.gelu(self.L(p + ".fc1", h))
            h = _ln(h + self.L(p + ".fc2", y), W[p + ".final_norm.weight"], W[p + ".final_norm.bias"])
        # sound memory snapshots, padded in front by WINDOW zeros
        m = mx.array(np.asarray(mel, np.float32)[:T])
        if m.shape[0] < T:
            m = mx.pad(m, ((0, T - m.shape[0]), (0, 0)))
        pad = mx.pad(m, ((0, 3), (0, 0)))
        x = (pad[1:-2] + pad[2:-1] + pad[3:]) / 3.
        x = x - x.mean(-1, keepdims=True)
        x = x / (mx.sqrt((x * x).sum(-1, keepdims=True)) + 1e-6)
        xpad = mx.pad(x, ((WINDOW, 0), (0, 0)))
        song = dict(T=T, M=M, enc_f=enc_f, frame_f=frame_f, ck=ck, cv=cv, pk=pk, pv=pv, x=x, xpad=xpad)
        mx.eval(list(v for v in song.values() if isinstance(v, mx.array)) + ck + cv + pk + pv)
        return song

    # ------------------------------------------------------------ frame A: embed -> encoder -> routing
    def _frame_a(self, prev, outer, enc_ft, conv, ssm, qprev):
        W = self.W
        e = W["hn.frame_embed.weight"][prev + self.lane_off].sum(-2) / 4
        e = e + outer + enc_ft[None]
        h, conv, ssm = self.mamba("hn.encoder", e, conv, ssm)
        qn = self._norm(self.L("hn.routing.q", h))
        kn = self._norm(self.L("hn.routing.k", h))
        cos = (qprev * kn).sum(-1)
        p = mx.clip((1 - cos) / 2, 0, 1)
        bm = p >= .5
        x = mx.concatenate((h, mx.broadcast_to(W["hn.pad_main"], h.shape)), -1) + self.main_c
        return h, p, bm, x, qn, conv, ssm

    def _frame_a0(self, outer, enc_ft, conv, ssm):
        W = self.W
        R = outer.shape[0]
        e = mx.broadcast_to(W["hn.bos"], (R, W["hn.bos"].shape[0])) + outer + enc_ft[None]
        h, conv, ssm = self.mamba("hn.encoder", e, conv, ssm)
        qn = self._norm(self.L("hn.routing.q", h))
        p = mx.ones((R,))
        bm = p >= .5
        x = mx.concatenate((h, mx.broadcast_to(W["hn.pad_main"], h.shape)), -1) + self.main_c
        return h, p, bm, x, qn, conv, ssm

    @staticmethod
    def _norm(v):
        return v / mx.maximum(mx.sqrt((v * v).sum(-1, keepdims=True)), 1e-12)

    # ------------------------------------------------------------ frame B: Transformer decoder + main step for rows `sub`
    def frame_b(self, st, song, sub, t, Lb):
        W = self.W
        k = len(sub)
        hd = 512 // self.H
        sub_a = mx.array(np.asarray(sub, np.int32))
        n = st["n_np"][sub]
        slot = np.minimum(n, self.limit - 1)
        slot_r = slot + 4
        slot_a, slot_ra = mx.array(slot.astype(np.int32)), mx.array(slot_r.astype(np.int32))
        x = st["x"][sub_a]
        pos = W["dec.position_embedding.weight"][slot_a + 6]
        tick = min(t, 29999) + self.time_start
        tok = W["dec.token_embedding.weight"][tick][None] + pos + self.L("den.inp", x) + self.cond[sub_a]
        h = _ln(tok, W["dec.embedding_norm.weight"], W["dec.embedding_norm.bias"])     # k 512
        split = lambda y: y.reshape(k, self.H, hd)
        sc = 1 / math.sqrt(hd)

        def self_attn(q, kk, vv, bufk, bufv, slots):
            # per-row KV caches [H, cap, hd]: write this chunk's key/value at its slot, attend to keys <= slot
            outs = []
            for i, r in enumerate(sub):
                sl = int(slots[i])
                bufk[r][:, sl:sl + 1] = kk[i][:, None]
                bufv[r][:, sl:sl + 1] = vv[i][:, None]
                outs.append(mx.fast.scaled_dot_product_attention(q[i][None, :, None], bufk[r][None, :, :sl + 1],
                                                                 bufv[r][None, :, :sl + 1], scale=sc)[0, :, 0])
            return (outs[0][None] if k == 1 else mx.stack(outs)).astype(mx.float32)       # k H hd
        for li in range(6):
            p = f"dec.layers.{li}"
            kk = split(self.L(p + ".self_attn.k", h)).astype(self.dt)
            vv = split(self.L(p + ".self_attn.v", h)).astype(self.dt)
            q = split(self.L(p + ".self_attn.q", h)).astype(self.dt)                        # k H hd
            a = self_attn(q, kk, vv, st["rk"][li], st["rv"][li], slot_r)
            h = _ln(h + self.L(p + ".self_attn.out", a.reshape(k, -1)), W[p + ".self_attn_norm.weight"], W[p + ".self_attn_norm.bias"])
            q = split(self.L(p + ".cross_attn.q", h)).transpose(1, 0, 2)[None].astype(self.dt)   # 1 H k hd
            a = mx.fast.scaled_dot_product_attention(q, song["ck"][li], song["cv"][li], scale=1 / math.sqrt(hd))
            a = a[0].transpose(1, 0, 2).astype(mx.float32)                                  # k H hd
            h = _ln(h + self.L(p + ".cross_attn.out", a.reshape(k, -1)), W[p + ".cross_attn_norm.weight"], W[p + ".cross_attn_norm.bias"])
            h = _ln(h + self.L(p + ".fc2", nn.gelu(self.L(p + ".fc1", h))), W[p + ".final_norm.weight"], W[p + ".final_norm.bias"])
        z = self.L("den.out", h)
        # main: RoPE causal transformer over chunks
        xm = x
        dm = 512 // self.Hm
        sc = 1 / math.sqrt(dm)
        for li in range(6):
            p = f"hn.main.blocks.{li}"
            qkv = self.L(p + ".qkv", _rms(xm, W[p + ".n1.weight"])).reshape(k, 3, self.Hm, dm)
            q, kk, vv = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q, kk = self._rope(q, slot_a), self._rope(kk, slot_a)
            a = self_attn(q.astype(self.dt), kk.astype(self.dt), vv.astype(self.dt), st["mk"][li], st["mv"][li], slot)
            xm = xm + self.L(p + ".o", a.reshape(k, -1))
            gu = self.L(p + ".up", _rms(xm, W[p + ".n2.weight"]))
            g, u = gu[:, :gu.shape[1] // 2], gu[:, gu.shape[1] // 2:]
            xm = xm + self.L(p + ".down", nn.silu(g) * u)
        z = _rms(xm, W["hn.main.final.weight"]) + z
        st["z"][sub_a] = z[:, :256]

    @staticmethod
    def _rope(x, pos, base=10000.):
        """model.rope at per-row positions: x [k, h, d] (interleaved pairs)."""
        d = x.shape[-1]
        freq = base ** (-mx.arange(0, d, 2, dtype=mx.float32) / d)
        ang = pos.astype(mx.float32)[:, None, None] * freq
        cos, sin = mx.cos(ang), mx.sin(ang)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return mx.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).reshape(x.shape)

    # ------------------------------------------------------------ frame C: dechunk -> decoder -> head -> decode rule
    def _frame_c(self, s, frame_ft, xpad, xt, nz, hist, t_arr):
        """s: dict of row state arrays; frame_ft [256]; xpad [WINDOW + T, 64] snapshots (frame s at WINDOW + s); xt [64];
        nz [R, 16, 4] Gumbel noise of frame t; hist [R, WINDOW, 16] ring buffer of onset lanes (frame s at s % WINDOW);
        t_arr: int32 scalar frame index."""
        W = self.W
        R = s["h"].shape[0]
        bm = s["bm"]
        pc = mx.clip(s["p"], 1e-4, 1 - 1e-4)[:, None]
        new = mx.exp(mx.log1p(-pc)) * s["ema"] + s["z"] * pc
        ema = mx.where(bm[:, None], new, s["ema"])
        n = s["n"] + bm.astype(mx.int32)
        y = ema + self.L("hn.residual_proj", s["h"]) + frame_ft[None]
        # sound memory (similarities shared by all rows)
        wr = mx.arange(WINDOW)
        sims = mx.take(xpad, t_arr + wr, 0) @ xt                               # frames t-W..t-1 (ordered)
        sims = mx.take(sims, (wr - t_arr) % WINDOW, 0)                         # ring order: slot i = frame with s % W == i
        ok = hist.max(-1) > 0                                                  # R W
        any_ok = ok.any(-1)
        w = mx.softmax(mx.where(ok, BETA * sims[None], -1e9), -1) * any_ok[:, None]
        fl = (w[:, :, None] * hist).sum(1)                                     # R 16
        ms = mx.maximum(mx.where(ok, sims[None], -1.).max(-1), 0.) * any_ok
        fsm = mx.concatenate((fl, ms[:, None]), -1)                            # R 17
        y = y + self.L("den.soundmem", fsm)
        feat, dconv, dssm = self.mamba("hn.decoder", y, s["dconv"], s["dssm"])
        raw = self.L("hn.head", feat).reshape(R, 16, 8)
        raw = raw + fsm[:, :16, None] * W["den.smhead.a"] + fsm[:, :16, None] * ms[:, None, None] * W["den.smhead.b"]
        before = s["before"]
        group = self.GROUP[before]                                             # R 16 4
        tg = s["tau"][:, None, None]
        tg = mx.where(before[..., None] == 1, s["ln_tau"][:, None, None], tg)
        unseen = self.UNSEEN[group]
        young = (before == 1) & (s["ln_age"] + 1 < self.ln_min)
        z0 = mx.zeros_like(young)
        ban = mx.stack((z0, young, young, young), -1) | mx.stack((z0, z0, z0, before == 0), -1)
        unseen = unseen | (ban if self.ln_min > 0 else mx.zeros_like(ban))
        unseen = unseen | (self.HEADBAN[before] & s["no_ln"][:, None, None])
        if self.jack_on:
            fast = (s["on_age"] + 1 < s["jmin"][:, None]) & self.keylane[None]
            unseen = unseen | (self.ONSET[group] & fast[..., None])
        tr = {}
        if self.trans_on:
            age1 = s["tr_age"] + 1
            gb = sum((age1 >= e).astype(mx.int32) for e in self.tr_edges)       # R 2
            last = s["tr_last"]
            d = mx.abs(self.ar7[None, None, :] - last[..., None])              # R 2 7
            bias = mx.take_along_axis(self.tr_gap.reshape(R, -1), (gb[..., None] * 7 + mx.minimum(d, 6)).reshape(R, -1), 1).reshape(R, 2, 7)
            stair = (s["tr_dir"] != 0)[..., None] & (self.ar7[None, None, :] == (last + s["tr_dir"])[..., None])
            bias = (bias + stair.astype(mx.float32) * self.tr_stair[:, None, None]) * (last >= 0)[..., None].astype(mx.float32)
            if self.trill_w:
                tri = ((s["tr_prev"] >= 0) & (s["tr_prev"] != last) & (last >= 0) & (age1 < self.trill_f))[..., None] \
                      & (self.ar7[None, None, :] == s["tr_prev"][..., None])
                bias = bias + self.trill_w * tri.astype(mx.float32)
            if self.stair_any:
                stw = ((s["tr_dir"] != 0) & (last >= 0) & (age1 < self.stair_fr))[..., None] \
                      & (self.ar7[None, None, :] == (last + s["tr_dir"])[..., None])
                bias = bias + self.stair_wr[:, None, None] * stw.astype(mx.float32)
            if self.skip2_w:
                skw = ((last >= 0) & (age1 < self.skip2_f))[..., None] & (d == 2)
                bias = bias + self.skip2_wr[:, None, None] * skw.astype(mx.float32)
            zc = mx.zeros((R, 1))
            b16 = mx.concatenate((bias[:, 0], zc, bias[:, 1], zc), -1)
            raw = raw + b16[..., None] * self.ONSETf[None, None, :]
        if self.scr_bias:
            raw = raw - self.scr_bias * self.scrlane[None, :, None] * self.ONSETf[None, None, :]
        lpr = self.LOG_PRIOR[group]                                            # R 16 4
        # lane-by-lane AR, lanes 0..15
        ex = self.L("den.lar.x", feat)
        acc = mx.zeros_like(ex)
        lanew = W["den.lar.lane.weight"]
        lw_o, lb_o = self._lin["den.lar.o"]
        E = W["den.lar.e.weight"]
        preds, deltas = [], []
        for j in range(0 if self.fused else 16):
            dj = (nn.gelu(ex + acc + lanew[j]).astype(lw_o.dtype) @ lw_o + lb_o).astype(mx.float32)    # R 8
            gj = group[:, j]                                                   # R 4
            lpj = mx.take_along_axis(raw[:, j] + dj, gj, -1) + tg[:, j] * lpr[:, j]
            lpj = mx.where(unseen[:, j], -mx.inf, lpj)
            lpj = lpj - mx.logsumexp(lpj, -1, keepdims=True)
            scj = lpj / self.temp + nz[:, j]
            pj = mx.take_along_axis(gj, mx.argmax(scj, -1, keepdims=True), -1)[:, 0]
            acc = acc + E[pj + 8 * j]
            preds.append(pj)
        if self.fused:
            pred = K.lane_ar(ex, raw, group, unseen, lpr, mx.broadcast_to(tg[..., 0], (R, 16)), nz, self.temp, self.KL)
        else:
            pred = mx.stack(preds, -1)                                         # R 16
        sp = s["sp"]
        pred = mx.where(sp[:, None], mx.concatenate((pred[:, :8], pred[:, :8] * self.sp_copy), -1), pred)
        on = self.ONSET[pred]
        ln_age = mx.where((pred == 2) | (pred == 6), 0, s["ln_age"] + 1)
        out = dict(s, ema=ema, n=n, dconv=dconv, dssm=dssm, ln_age=ln_age, before=self.AFTER[pred], prev=pred)
        if self.jack_on:
            out["on_age"] = mx.where(on, 0, s["on_age"] + 1)
        if self.trans_on:
            dirs, prevs, lasts, ages = [], [], [], []
            for sd_, (k0, sc) in enumerate(((0, 7), (8, 15))):
                kk = on[:, k0:k0 + 7]
                cnt = kk.astype(mx.int32).sum(-1)
                scr = on[:, sc]
                one = (cnt == 1) & ~scr
                brk = (cnt >= 2) | scr
                lane = mx.argmax(kk.astype(mx.int32), -1).astype(mx.int32)
                ol = s["tr_last"][:, sd_]
                dd = lane - ol
                ndir = mx.where((ol >= 0) & (mx.abs(dd) == 1), dd, 0)
                dirs.append(mx.where(one, ndir, mx.where(brk, 0, s["tr_dir"][:, sd_])))
                prevs.append(mx.where(one, ol, mx.where(brk, -1, s["tr_prev"][:, sd_])))
                lasts.append(mx.where(one, lane, mx.where(brk, -1, ol)))
                ages.append(mx.where(one | brk, 0, s["tr_age"][:, sd_] + 1))
            out.update(tr_dir=mx.stack(dirs, -1), tr_prev=mx.stack(prevs, -1), tr_last=mx.stack(lasts, -1),
                       tr_age=mx.stack(ages, -1))
        slot = (t_arr % WINDOW)
        hist = mx.where((wr == slot)[None, :, None], self.ON_E[pred][:, None, :], hist)
        return out, pred, hist

    # ------------------------------------------------------------ decode
    def decode(self, song, cond, sp, noise, no_ln, mirror=None, flip=None, directional=None, tau_row=None, ln_tau=1.0,
               temp=1.0, ln_min=3, env=None, progress=None):
        """cond [R, 29]; sp [R] bool; noise [R, T, 16, 4] Gumbel (np/mx) or None (greedy); no_ln [R] bool.
        Returns canvas [R, T, 16] uint8 (numpy)."""
        env = dict(os.environ) if env is None else env
        W = self.W
        T = song["T"]
        R = len(cond)
        cond = mx.array(np.asarray(cond, np.float32))
        mirror = mx.zeros((R,), mx.int32) if mirror is None else mx.array(mirror)
        flip = mx.zeros((R,), mx.int32) if flip is None else mx.array(flip)
        directional = mx.zeros((R, 8)) if directional is None else mx.array(directional)
        sp_np = np.asarray(sp, bool)
        # conditions
        outer = self.L("hn.cond_outer", cond) + W["hn.mirror.weight"][mirror] + W["hn.flip.weight"][flip] + self.L("hn.directional", directional)
        self.main_c = self.L("hn.cond_main", cond) + W["hn.mirror_main.weight"][mirror] + W["hn.flip_main.weight"][flip]
        self.cond = self.L("den.cond", cond)
        self.lane_off = W["hn.lane_offset"].astype(mx.int32)
        self.temp, self.ln_min, self.sp_copy = float(temp), int(ln_min), 1
        # decode-rule state
        jsp, jdp = int(env.get("DEC_JACK_SP", 0)), int(env.get("DEC_JACK_DP", 0))
        self.jack_on = bool(jsp or jdp)
        kl = np.ones(16, bool); kl[7] = kl[15] = False
        self.keylane = mx.array(kl)
        self.scr_bias = float(env.get("DEC_SCR_BIAS", 0))
        self.scrlane = mx.array((~kl).astype(np.float32))
        tp = env.get("DEC_TRANS", "")
        self.trans_on = bool(tp)
        lvl = np.asarray(cond)[:, 0] * 40
        if self.trans_on:
            TT = json.load(open(tp)); Wt = float(env.get("DEC_TRANS_W", 1))
            sp_max = float(env.get("DEC_TRANS_SP_MAX", 999)); dp_max = float(env.get("DEC_TRANS_DP_MAX", 999))
            gt = np.zeros((R, 4, 7), np.float32); stt = np.zeros(R, np.float32)
            for r in range(R):
                md = "SP" if sp_np[r] else "DP"; e = TT["bands"][md]; L_ = float(lvl[r])
                bd = "lo" if L_ < e[0] else ("mid" if L_ < e[1] else "hi")
                Wr = 0. if L_ >= (sp_max if md == "SP" else dp_max) else Wt
                gt[r] = np.array(TT["table"][md][bd]["gap"]) * Wr; stt[r] = TT["table"][md][bd]["stair"] * Wr
            self.tr_gap, self.tr_stair = mx.array(gt), mx.array(stt)
            self.tr_edges = [int(x) for x in TT["gap_edges"]][:3]
            self.trill_w = float(env.get("DEC_TRILL", 0)); self.trill_f = int(env.get("DEC_TRILL_F", 15))
            stair_w = float(env.get("DEC_STAIR", 0)); stair_f = int(env.get("DEC_STAIR_F", 30))
            sf_dp = int(env.get("DEC_STAIR_F_DP", stair_f))
            self.stair_fr = mx.array(np.where(sp_np, stair_f, sf_dp).astype(np.int32))[:, None]
            sw_dp = float(env.get("DEC_STAIR_DP", 0))
            swr = np.where(sp_np, stair_w, sw_dp).astype(np.float32)
            sp_minlv = float(env.get("DEC_STAIR_SP_MINLV", -99)); sw_lo = float(env.get("DEC_STAIR_SP_LO", stair_w))
            swr = np.where(sp_np & (lvl < sp_minlv), sw_lo, swr).astype(np.float32)
            self.stair_wr = mx.array(swr)
            self.stair_any = bool(stair_w or (swr != 0).any())
            self.skip2_w = float(env.get("DEC_SKIP2_DP", 0)); self.skip2_f = int(env.get("DEC_SKIP2_F", 16))
            self.skip2_wr = mx.array(np.where(sp_np, 0., self.skip2_w).astype(np.float32))
            self.ar7 = mx.arange(7)
        # row state
        hd = 512 // self.H
        dm = 512 // self.Hm
        cap = 4 + min(self.limit, max(256, T // 6 + 128))
        cap = int(os.environ.get("MLX_CAP0", cap))           # test hook: start small to exercise cache growth
        mkpre = lambda li, pk: [mx.concatenate((pk[li].astype(self.dt), mx.zeros((self.H, cap - 4, hd), self.dt)), 1)
                                for _ in range(R)]
        st = dict(rk=[mkpre(li, song["pk"]) for li in range(6)], rv=[mkpre(li, song["pv"]) for li in range(6)],
                  mk=[[mx.zeros((self.Hm, cap - 4, dm), self.dt) for _ in range(R)] for _ in range(6)],
                  mv=[[mx.zeros((self.Hm, cap - 4, dm), self.dt) for _ in range(R)] for _ in range(6)],
                  z=mx.zeros((R, 256)))
        mx.eval([a for L_ in st["rk"] + st["rv"] + st["mk"] + st["mv"] for a in L_])
        cdim = self.di + 2 * self.n
        s = dict(h=mx.zeros((R, 256)), p=mx.zeros((R,)), bm=mx.zeros((R,), mx.bool_), ema=mx.zeros((R, 256)),
                 z=st["z"], n=mx.zeros((R,), mx.int32),
                 dconv=[mx.zeros((R, cdim, 4)) for _ in range(4)], dssm=[mx.zeros((R, self.h, self.hd, self.n)) for _ in range(4)],
                 before=mx.zeros((R, 16), mx.int32), prev=mx.zeros((R, 16), mx.int32), ln_age=mx.zeros((R, 16), mx.int32),
                 tau=mx.array(np.ones(R, np.float32) if tau_row is None else np.asarray(tau_row, np.float32)),
                 ln_tau=mx.array(np.full(R, 1.0 if ln_tau is None else ln_tau, np.float32)),
                 no_ln=mx.array(np.asarray(no_ln, bool)), sp=mx.array(sp_np),
                 jmin=mx.array(np.where(sp_np, jsp, jdp).astype(np.int32)), on_age=mx.full((R, 16), 10 ** 6, mx.int32))
        if self.trans_on:
            s.update(tr_last=mx.full((R, 2), -1, mx.int32), tr_prev=mx.full((R, 2), -1, mx.int32),
                     tr_dir=mx.zeros((R, 2), mx.int32), tr_age=mx.full((R, 2), 10 ** 6, mx.int32))
        econv = [mx.zeros((R, cdim, 4)) for _ in range(4)]
        essm = [mx.zeros((R, self.h, self.hd, self.n)) for _ in range(4)]
        qprev = mx.zeros((R, 256))
        if noise is None:
            nz_all = None
        else:
            nz_all = mx.array(np.asarray(noise, np.float32)) if not isinstance(noise, mx.array) else noise
        hist = mx.zeros((R, WINDOW, 16), mx.float32)          # ring buffer of onset lanes (frame s at s % WINDOW)
        self._fa = mx.compile(self._frame_a)                  # compiled per call: row constants / rule flags are baked in
        self._fc = mx.compile(self._frame_c)
        canvas = np.zeros((R, T, 16), np.uint8)
        enc_f, frame_f, xpad, x = song["enc_f"], song["frame_f"], song["xpad"], song["x"]
        warange = mx.arange(WINDOW)
        n_np = np.zeros(R, np.int64)
        Lb = 128
        zeros_nz = mx.zeros((R, 16, 4))
        preds = []
        for t in range(T):
            if t % 64 == 0:
                need = 4 + int(n_np.max()) + 65
                if need > cap and cap < 4 + self.limit:          # unusually dense song: grow the KV caches (same values)
                    new = min(4 + self.limit, max(need + 128, 2 * cap))
                    grow = lambda L_: [mx.concatenate((a_, mx.zeros((a_.shape[0], new - cap, a_.shape[2]), a_.dtype)), 1)
                                       for a_ in L_]
                    for key in ("rk", "rv", "mk", "mv"):
                        st[key] = [grow(L_) for L_ in st[key]]
                    mx.eval([a_ for key in ("rk", "rv", "mk", "mv") for L_ in st[key] for a_ in L_])
                    cap = new
                Lb = min(cap, -(-need // 128) * 128)
            if t == 0:
                h, p, bm, xr, qn, econv, essm = self._frame_a0(outer, enc_f[0], econv, essm)
            else:
                h, p, bm, xr, qn, econv, essm = self._fa(s["prev"], outer, enc_f[t], econv, essm, qprev)
            qprev = qn
            s.update(h=h, p=p, bm=bm)
            st["x"] = xr
            bm_np = np.array(bm)
            sub = np.flatnonzero(bm_np)
            if len(sub):
                st["n_np"] = n_np
                st["z"] = s["z"]
                self.frame_b(st, song, sub, t, Lb)
                s["z"] = st["z"]
                n_np = n_np + bm_np
            nz = nz_all[:, t] if nz_all is not None else zeros_nz
            s, pred, hist = self._fc(s, frame_f[t], xpad, x[t], nz, hist, mx.array(t, mx.int32))
            mx.async_eval(s["prev"], s["ema"], hist)
            preds.append(pred)
            if t % 256 == 255:
                mx.eval(preds[-256:])
                if progress:
                    progress(t + 1, T)
        P = mx.stack(preds, 1)
        canvas[:] = np.array(P.astype(mx.uint8))
        return canvas

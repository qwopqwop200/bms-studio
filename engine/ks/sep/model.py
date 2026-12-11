"""Keysound separation network in MLX: SubRoformer-B 4-stem 48 kHz (see LICENSE in this folder) conditioned on the
chart (FiLM from a chart-grid encoder) and split into per-note voices (voice FiLM, cross-voice attention, softmax shares
over voices of the pretrained "other" mask head).

The network is a pure function of a flat {name: array} parameter dict. Matmuls / convs / attention run in the compute
dtype (bf16), norms and the whole DSP frontend (subband analysis, STFT, iSTFT, subband synthesis) in fp32.
Layout is channels-last: features [B, T, K, D].

DSP (exact rewrites of the SubRoformer subband filter bank):
- analysis: analytic signal -> 128-band polyphase FFT conv / 60x decimation -> demodulation -> 32-point complex STFT
  (hop 8, reflect centre, normalised).
- synthesis: iSTFT as a 32x32 real matmul + 4-way overlap-add; the 60x polyphase upsampling, per-band modulation and
  band sum are folded into ONE 256->60 channel FFT convolution at the low rate.
The fixed filter-bank tables (w, up, f_center) are read from subband_filter.npz.
"""
import math
from pathlib import Path

import numpy as np
import mlx.core as mx
import yaml

from .flash_attn import flash_attention

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'subroformer_base_4stem.yaml'
DSP = HERE / 'subband_filter.npz'
SR = 48000
COND_HZ = 100
SLOTS = 16
COND_CH = 128
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
VOICES = 32  # output stems: note k of the chart (in (start, lane) order) -> voice k % VOICES; BGM = mix - sum
PRE_S = 2.0  # chart context before the crop (s), seen by the chart and voice encoders
G_CH = 2 * SLOTS + 3   # global chart grid: lane onsets (16), total onsets, any onset, lane holds (16), DP
V_CH = 3 + SLOTS       # voice track: onsets, lane one-hot at onsets (16), LN held, time since the voice's last onset
VOICE_CH = 64
V_DIL = (1, 2, 4, 8, 16)
# cross-voice attention before the mask head: at every (frame, band group) the voices that sound in the crop attend to
# each other, so simultaneous notes can divide the spectrum before each voice's mask is made
XATTN = 1
XA_GROUPS = 16   # bands pooled into this many contiguous groups (128 bands -> 8 per group)
XA_HEADS = 4

CFG = yaml.safe_load(open(CONFIG))['model']
DIM = CFG['dim']                     # 576
HEAD = CFG['dim_head']               # 32
N_FFT = CFG['n_fft']                 # 32
HOP = CFG['stft_hop_length']         # 8
PATCH_T = CFG['patch_size'][0]       # 4
N_LAYERS = CFG['n_layers']           # 12
FACTOR = max(SR // 800, 1)           # 60
FEAT = CFG['audio_channels'] * N_FFT * 2  # 128
C = CFG['audio_channels']


# ----------------------------------------------------------------------------------------------------------- params
def _tf_block(p, d, ff):
    return [(f'{p}.norm1.scale', (d,)), (f'{p}.norm2.scale', (d,)),
            (f'{p}.attn.qkv_linear.weight', (3 * d, d)), (f'{p}.attn.qkv_linear.bias', (3 * d,)),
            (f'{p}.attn.norm_q.scale', (d,)), (f'{p}.attn.norm_k.scale', (d,)),
            (f'{p}.attn.proj.weight', (d, d)), (f'{p}.attn.proj.bias', (d,)),
            (f'{p}.ffn.gate_proj.weight', (ff, d)), (f'{p}.ffn.gate_proj.bias', (ff,)),
            (f'{p}.ffn.up_proj.weight', (ff, d)), (f'{p}.ffn.up_proj.bias', (ff,)),
            (f'{p}.ffn.down_proj.weight', (d, ff)), (f'{p}.ffn.down_proj.bias', (d,))]


def _mix_block(p, d):
    h = int(d * 4 * 2 // 3)
    return [(f'{p}.pwconv.weight', (d, 1, 7)), (f'{p}.pwconv.bias', (d,)), (f'{p}.norm.scale', (d,)),
            (f'{p}.proj.weight', (2 * h, d)), (f'{p}.proj.bias', (2 * h,)),
            (f'{p}.grn.gamma', (1, 1, h)), (f'{p}.grn.beta', (1, 1, h)),
            (f'{p}.proj_out.weight', (d, h)), (f'{p}.proj_out.bias', (d,))]


def param_specs():
    """Ordered (name, shape) list of the network parameters."""
    s = [('base.down.weight', (DIM, FEAT, PATCH_T, 1)), ('base.down.bias', (DIM,)),
         ('base.up.weight', (DIM, FEAT, PATCH_T, 1)), ('base.up.bias', (FEAT,)),
         ('base.fusion.norm_dec.scale', (1, FEAT, 1, 1)), ('base.fusion.norm_enc.scale', (1, FEAT, 1, 1)),
         ('base.fusion.proj_in.weight', (4 * FEAT, 2 * FEAT, 1, 1)), ('base.fusion.proj_in.bias', (4 * FEAT,)),
         ('base.fusion.proj_out.weight', (FEAT, 2 * FEAT, 1, 1)), ('base.fusion.proj_out.bias', (FEAT,))]
    for grp in ('pre_blocks', 'post_blocks'):
        s += _mix_block(f'base.{grp}.0.time_block', FEAT) + _tf_block(f'base.{grp}.0.freq_block', FEAT, FEAT * 4 * 2 // 3)
    for i in range(N_LAYERS):
        for ax in ('time_block', 'freq_block'):
            s += _tf_block(f'base.blocks.{i}.block.{ax}', DIM, DIM * 4 * 2 // 3)
        s += [(f'base.blocks.{i}.film.weight', (2 * DIM, COND_CH)), (f'base.blocks.{i}.film.bias', (2 * DIM,))]
    # one mask head; in the voices model it is shared by all voices (each voice modulates its input by its own FiLM)
    s += [('base.stem_mask_heads.0.weight', (FEAT, FEAT, 1, 1)), ('base.stem_mask_heads.0.bias', (FEAT,))]
    s += [('chart.inp.weight', (COND_CH, G_CH, 5)), ('chart.inp.bias', (COND_CH,))]
    for j in range(len(DILATIONS)):
        s += [(f'chart.convs.{j}.weight', (COND_CH, COND_CH, 3)), (f'chart.convs.{j}.bias', (COND_CH,))]
    for j in range(len(DILATIONS)):
        s += [(f'chart.norms.{j}.weight', (COND_CH,)), (f'chart.norms.{j}.bias', (COND_CH,))]
    s += [('chart.mode_emb', (2, COND_CH)),     # SP / DP
          ('chart.flip_emb', (2, COND_CH)),     # FLIP off / on (DP sides swapped)
          ('chart.mirror_emb', (4, COND_CH))]   # side * 2 + MIRROR off / on
    s += [('voice.inp.weight', (VOICE_CH, V_CH, 5)), ('voice.inp.bias', (VOICE_CH,))]
    for j in range(len(V_DIL)):
        s += [(f'voice.convs.{j}.weight', (VOICE_CH, VOICE_CH, 3)), (f'voice.convs.{j}.bias', (VOICE_CH,))]
    for j in range(len(V_DIL)):
        s += [(f'voice.norms.{j}.weight', (VOICE_CH,)), (f'voice.norms.{j}.bias', (VOICE_CH,))]
    s += [('voice.film.weight', (2 * FEAT, VOICE_CH)), ('voice.film.bias', (2 * FEAT,))]
    s += [('voice.gate.weight', (1, VOICE_CH)), ('voice.gate.bias', (1,))]   # per-voice share, softmax over voices
    s += [('voice.bgate.weight', (1, FEAT))]   # + per-(time, band) share logit from the voice-modulated features
    for i in range(XATTN):
        p = f'voice.xattn.{i}'
        s += [(f'{p}.norm1.scale', (FEAT,)), (f'{p}.qkv.weight', (3 * FEAT, FEAT)), (f'{p}.qkv.bias', (3 * FEAT,)),
              (f'{p}.proj.weight', (FEAT, FEAT)), (f'{p}.proj.bias', (FEAT,)), (f'{p}.norm2.scale', (FEAT,)),
              (f'{p}.ffn.weight', (4 * FEAT, FEAT)), (f'{p}.ffn.bias', (4 * FEAT,)),
              (f'{p}.ffn_out.weight', (FEAT, 2 * FEAT)), (f'{p}.ffn_out.bias', (FEAT,))]
    if XATTN:
        s += [('voice.xattn.out.weight', (2 * FEAT, FEAT)), ('voice.xattn.out.bias', (2 * FEAT,))]
    return s


# parameters kept in fp32 (norm parameters multiply fp32 normalised activations)
def keep_fp32(name):
    return name.endswith('.scale') or '.grn.' in name or name.startswith(('chart.norms.', 'voice.norms.'))


def dsp_buffers():
    z = np.load(DSP)
    return {k: z[k].astype(np.float32) for k in ('w', 'up', 'f_center')}


# ----------------------------------------------------------------------------------------------------- chart grid
def chart_inputs(notes, prev, dp, n_samples, sr=SR):
    """Voices model inputs from crop-relative notes [N, 4] (start, slot, LN end | -1, voice; samples at sr, negative =
    before the crop) of the window [-PRE_S, n): grid [B, G_CH, cells] and voice tracks [B, V, V_CH, cells] over
    PRE_S + crop at COND_HZ, already transformed (log1p counts). prev [B, V]: last onset of each voice before the
    window (samples, < -1e8 = none), for the 'time since last onset' channel."""
    V = VOICES
    pre = int(round(PRE_S * COND_HZ))
    cells = pre + math.ceil(n_samples * COND_HZ / sr)
    B = len(notes)
    g = np.zeros((B, G_CH, cells), np.float32)
    vt = np.zeros((B, V, V_CH, cells), np.float32)
    cidx = np.arange(cells)
    for b, nt in enumerate(notes):
        nt = np.asarray(nt, np.int64).reshape(-1, 4)
        g[b, G_CH - 1] = float(dp[b])
        last = np.full(V, -10 ** 9, np.float64)
        pv = np.asarray(prev[b], np.int64)
        ok = pv > -10 ** 8
        last[ok] = (pv[ok] * COND_HZ / sr) + pre          # onset cell (may be < 0)
        onset_cells = [[] for _ in range(V)]
        if len(nt):
            c0 = (nt[:, 0] * COND_HZ // sr) + pre
            on = (c0 >= 0) & (c0 < cells)
            sl, vo = np.clip(nt[:, 1], 0, SLOTS - 1), nt[:, 3] % V
            np.add.at(g[b], (sl[on], c0[on]), 1.)
            np.add.at(vt[b], (vo[on], 0, c0[on]), 1.)
            np.add.at(vt[b], (vo[on], 1 + sl[on], c0[on]), 1.)
            for j in np.nonzero(on)[0]:
                onset_cells[vo[j]].append(c0[j])
            for j in np.nonzero(c0 < 0)[0]:                 # LN heads before the window still set 'last'
                last[vo[j]] = max(last[vo[j]], c0[j])
            ln = np.nonzero(nt[:, 2] >= 0)[0]
            for j in ln:
                a0 = max(int(c0[j]), 0)
                e = min(int(nt[j, 2] * COND_HZ // sr) + pre, cells)
                if e > a0:
                    g[b, SLOTS + 2 + sl[j], a0:e] += 1.
                    vt[b, vo[j], 1 + SLOTS, a0:e] += 1.
        for v in range(V):   # seconds since the voice's last onset (10 s if none yet)
            lo = np.full(cells, last[v])
            if onset_cells[v]:
                mark = np.full(cells, -np.inf)
                mark[np.asarray(onset_cells[v])] = np.asarray(onset_cells[v], np.float64)
                lo = np.maximum(lo, np.maximum.accumulate(mark))
            age = np.where(lo > -10 ** 8, (cidx - lo) / COND_HZ, 10.)
            vt[b, v, 2 + SLOTS] = np.log1p(np.clip(age, 0, 10.))
    g[:, SLOTS] = g[:, :SLOTS].sum(1)
    g[:, SLOTS + 1] = g[:, SLOTS] > 0
    g[:, :SLOTS + 1] = np.log1p(g[:, :SLOTS + 1])
    g[:, SLOTS + 2:2 * SLOTS + 2] = np.log1p(g[:, SLOTS + 2:2 * SLOTS + 2])
    vt[:, :, :1 + SLOTS] = np.log1p(vt[:, :, :1 + SLOTS])
    return g, vt


def interp_matrix(n_in, n_out):
    """Linear interpolation (align_corners=False) from n_in to n_out points as an [n_out, n_in] matrix."""
    m = np.zeros((n_out, n_in), np.float32)
    scale = n_in / n_out
    for i in range(n_out):
        src = max((i + .5) * scale - .5, 0.)
        i0 = min(int(math.floor(src)), n_in - 1)
        i1 = min(i0 + 1, n_in - 1)
        l1 = src - i0
        m[i, i0] += 1 - l1
        m[i, i1] += l1
    return m


class Frontend:
    """Fixed (non-trainable) DSP for one crop length. Tables are built once per length (float64 -> fp32)."""

    def __init__(self, n_samples, buffers=None):
        buf = buffers or dsp_buffers()
        self.L0 = n_samples
        self.L = n_samples + (-n_samples % FACTOR)
        self.Ld = self.L // FACTOR
        assert self.Ld % HOP == 0, 'crop length must be a multiple of 480 samples (10 ms)'
        self.T = self.Ld // HOP + 1
        self.Tp = self.T + (-self.T % PATCH_T)
        w, up, fc = buf['w'].astype(np.float64), buf['up'].astype(np.float64), buf['f_center'].astype(np.float32)
        K = self.K = len(fc)
        assert np.all(w[:, 0] == 0)
        omega32 = (fc / np.float32(SR / 2) * np.float32(math.pi)).astype(np.float32)
        omega = omega32.astype(np.float64)

        # analysis: polyphase decimating FFT conv (exact rewrite of the filter-bank analysis)
        fs = w.shape[1] // FACTOR                       # 800 taps per phase
        self.a_off = fs // 2 - 1
        self.Na = 1 << math.ceil(math.log2(self.Ld + fs - 1))
        wp = np.flip(w.reshape(K, fs, FACTOR).transpose(0, 2, 1), 2)  # [k, n2, n1] flipped
        H = np.fft.fft(wp, n=self.Na, axis=-1)          # [k, 60, Na]
        Ht = H.transpose(2, 1, 0)                       # [Na, 60, k]
        self.Ha_r, self.Ha_i = mx.array(Ht.real.astype(np.float32)), mx.array(Ht.imag.astype(np.float32))
        # demodulation phases, fp32-rounded: omega(f32) * (t*60)(f32)
        ph = (omega32[:, None] * (np.arange(self.Ld) * FACTOR).astype(np.float32)[None]).astype(np.float32)
        self.dem_c, self.dem_s = mx.array(np.cos(-ph.astype(np.float64)).astype(np.float32)), \
            mx.array(np.sin(-ph.astype(np.float64)).astype(np.float32))   # [k, Ld]

        gain = np.zeros(self.L, np.float32)
        gain[0], gain[1:self.L // 2], gain[self.L // 2] = 1, 2, 1
        self.gain = mx.array(gain)

        # STFT / iSTFT (n_fft 32, hop 8, hann periodic, centre reflect, normalized, two-sided)
        n = np.arange(N_FFT)
        win = 0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)
        ang = 2 * np.pi * np.outer(n, n) / N_FFT
        sc = 1 / math.sqrt(N_FFT)
        self.Fc = mx.array((win[:, None] * np.cos(ang) * sc).astype(np.float32))   # frame[n] -> X[f]
        self.Fs = mx.array((-win[:, None] * np.sin(ang) * sc).astype(np.float32))
        self.Ic = mx.array((np.cos(ang) * sc * win[None, :]).astype(np.float32))   # X[f] -> windowed frame[n]
        self.Is = mx.array((np.sin(ang) * sc * win[None, :]).astype(np.float32))
        env = np.zeros(self.Ld + N_FFT)
        for t in range(self.T):
            env[t * HOP:t * HOP + N_FFT] += win ** 2
        env = env[N_FFT // 2:N_FFT // 2 + self.Ld]
        assert env.min() > 1e-11
        self.inv_env = mx.array((1 / env).astype(np.float32))

        # synthesis: folded upsample(60x) + modulate + band sum -> 2K-in / 60-out FFT conv at the low rate
        taps = up.shape[0] // FACTOR                    # 200
        w2 = up.reshape(taps, FACTOR).T                 # [p, j] = up[j*60 + p]
        self.s_off = up.shape[0] // 2 // FACTOR         # 100 (filter-bank slice start 6000 = 100*60)
        assert up.shape[0] // 2 % FACTOR == 0
        self.Ns = 1 << math.ceil(math.log2(self.Ld + taps - 1))
        j, p = np.arange(taps), np.arange(FACTOR)
        phase = omega[:, None, None] * (FACTOR * j[None, None, :] + p[None, :, None])  # [k, p, j]
        g_r, g_i = w2[None] * np.cos(phase), w2[None] * np.sin(phase)
        G = np.concatenate([g_r, -g_i], 0) * FACTOR     # [2k, p, j]; the filter bank scales e by factor
        Gf = np.fft.rfft(G, n=self.Ns, axis=-1).transpose(2, 0, 1)  # [F, 2k, p]
        self.Gs_r, self.Gs_i = mx.array(Gf.real.astype(np.float32)), mx.array(Gf.imag.astype(np.float32))
        mph = omega[:, None] * (FACTOR * (np.arange(self.Ld) - self.s_off))[None]  # [k, Ld]
        self.mod_c, self.mod_s = mx.array(np.cos(mph).astype(np.float32)), mx.array(np.sin(mph).astype(np.float32))

    # ---- analysis: mix [B, C, L0] fp32 -> subbands (re, im) [B, C, K, Ld] -> features [B, T, K, FEAT]
    def analysis(self, mix):
        B = mix.shape[0]
        x = mix.astype(mx.float32)
        if self.L != self.L0:
            x = mx.pad(x, [(0, 0), (0, 0), (0, self.L - self.L0)])
        L = self.L
        X = mx.fft.fft(x.astype(mx.complex64), axis=-1)            # analytic signal
        xa = mx.fft.ifft(X * self.gain, axis=-1)            # [B, C, L] complex
        ph = xa.reshape(B * C, self.Ld, FACTOR).transpose(0, 2, 1)  # [(bc), n2, t1]
        P = mx.fft.fft(ph, n=self.Na, axis=-1)                     # [(bc), 60, Na]
        P = P.transpose(2, 0, 1)                                   # [Na, bc, 60]
        Pr, Pi = mx.real(P), mx.imag(P)
        Yr = Pr @ self.Ha_r - Pi @ self.Ha_i                       # [Na, bc, k]
        Yi = Pr @ self.Ha_i + Pi @ self.Ha_r
        Y = (Yr + 1j * Yi).transpose(1, 2, 0)                      # [bc, k, Na]
        y = mx.fft.ifft(Y, axis=-1)[..., self.a_off:self.a_off + self.Ld]
        yr, yi = mx.real(y), mx.imag(y)
        sr = yr * self.dem_c - yi * self.dem_s
        si = yr * self.dem_s + yi * self.dem_c
        sub = (sr.reshape(B, C, self.K, self.Ld), si.reshape(B, C, self.K, self.Ld))
        return sub, self.stft(*sub)

    def stft(self, sr, si):
        B, K = sr.shape[0], self.K
        h = N_FFT // 2

        def frames(v):  # reflect pad 16, frames of 32 every 8 -> [B, C, K, T, 32]
            v = mx.concatenate([v[..., 1:h + 1][..., ::-1], v, v[..., -h - 1:-1][..., ::-1]], -1)
            blk = v.reshape(B, C, K, self.T + 3, HOP)
            return mx.concatenate([blk[..., i:i + self.T, :] for i in range(N_FFT // HOP)], -1)
        fr, fi = frames(sr), frames(si)
        Xr = fr @ self.Fc - fi @ self.Fs                           # [B, C, K, T, F]
        Xi = fr @ self.Fs + fi @ self.Fc
        feat = mx.stack([Xr, Xi], -1)                              # [B, C, K, T, F, 2]
        return feat.transpose(0, 3, 2, 1, 4, 5).reshape(B, self.T, K, FEAT)  # channel = c*64 + f*2 + ri

    # ---- mask (features layout, fp32) -> estimate subbands -> waveform [B, C, L0]
    def synthesize(self, feat, mask):
        """feat [B, T, K, FEAT]; mask [B, T, K, FEAT] -> [B, C, L0], or mask [B, H, T, K, FEAT] -> [B, H, C, L0]."""
        B0, T, K = feat.shape[:3]
        H = 1 if mask.ndim == 4 else mask.shape[1]
        f = feat.reshape(B0, 1, T, K, C, N_FFT, 2)
        m = mask.astype(mx.float32).reshape(B0, H, T, K, C, N_FFT, 2)
        B = B0 * H
        er = (f[..., 0] * m[..., 0] - f[..., 1] * m[..., 1]).reshape(B, T, K, C, N_FFT)
        ei = (f[..., 0] * m[..., 1] + f[..., 1] * m[..., 0]).reshape(B, T, K, C, N_FFT)
        fr = er @ self.Ic - ei @ self.Is                           # [B, T, K, C, n] windowed frames
        fi = er @ self.Is + ei @ self.Ic

        def ola(v):
            v = v.transpose(0, 3, 2, 1, 4).reshape(B, C, K, T, N_FFT // HOP, HOP)
            q = N_FFT // HOP
            acc = sum(mx.pad(v[..., i, :], [(0, 0)] * 3 + [(i, q - 1 - i), (0, 0)]) for i in range(q))
            out = acc.reshape(B, C, K, (T + q - 1) * HOP)[..., N_FFT // 2:N_FFT // 2 + self.Ld]
            return out * self.inv_env
        sr, si = ola(fr), ola(fi)                                  # [B, C, K, Ld]
        out = self.synthesis(sr, si)
        return out if mask.ndim == 4 else out.reshape(B0, H, C, self.L0)

    def synthesis(self, sr, si):
        B = sr.shape[0]
        xr = sr * self.mod_c - si * self.mod_s                     # x~ = e * exp(j w 60 (s - 100))
        xi = sr * self.mod_s + si * self.mod_c
        x = mx.concatenate([xr, xi], 2).reshape(B * C, 2 * self.K, self.Ld)
        Xf = mx.fft.rfft(x, n=self.Ns, axis=-1).transpose(2, 0, 1)  # [F, bc, 2k]
        Xr, Xi = mx.real(Xf), mx.imag(Xf)
        Zr = Xr @ self.Gs_r - Xi @ self.Gs_i                       # [F, bc, 60]
        Zi = Xr @ self.Gs_i + Xi @ self.Gs_r
        z = mx.fft.irfft((Zr + 1j * Zi).transpose(1, 2, 0), n=self.Ns, axis=-1)  # [bc, 60, Ns]
        z = z[..., self.s_off:self.s_off + self.Ld]                # [bc, p, t1]
        out = z.transpose(0, 2, 1).reshape(B, C, self.L)
        return out[..., :self.L0]


def safe_norm(sq):
    """sqrt of a sum of squares, floored (a GRN channel can be exactly zero over the whole crop)."""
    return mx.sqrt(mx.maximum(sq, 1e-30))


def linear(x, P, name, dt):
    return x.astype(dt) @ P[f'{name}.weight'].T + P[f'{name}.bias']


def rmsnorm(x, scale, dt, eps=1e-6):
    """RMSNorm: fp32 statistics (fast.rms_norm accumulates in fp32); result in the compute dtype (it only feeds
    matmuls)."""
    if x.dtype == mx.float32:
        return mx.fast.rms_norm(x, scale, eps).astype(dt)
    return mx.fast.rms_norm(x, scale.astype(x.dtype), eps)


def attention(x, P, p, dt, heads):
    B, L, D = x.shape
    qkv = linear(x, P, f'{p}.qkv_linear', dt)
    q, k, v = mx.split(qkv, 3, axis=-1)
    # fast.rms_norm / fast.rope accumulate in fp32 internally; their I/O stays in the compute dtype
    q = mx.fast.rms_norm(q, P[f'{p}.norm_q.scale'].astype(dt), 1e-6)
    k = mx.fast.rms_norm(k, P[f'{p}.norm_k.scale'].astype(dt), 1e-6)

    def hd(a):
        return a.reshape(B, L, heads, HEAD).transpose(0, 2, 1, 3)
    q = mx.fast.rope(hd(q), HEAD, traditional=True, base=10000., scale=1., offset=0)
    k = mx.fast.rope(hd(k), HEAD, traditional=True, base=10000., scale=1., offset=0)
    v = hd(v).astype(dt)
    if L <= 128:
        o = flash_attention(q, k, v, HEAD ** -.5)
    else:
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD ** -.5)
    return linear(o.transpose(0, 2, 1, 3).reshape(B, L, D), P, f'{p}.proj', dt)


def transformer(x, P, p, dt):
    D = x.shape[-1]
    x = x + attention(rmsnorm(x, P[f'{p}.norm1.scale'], dt), P, f'{p}.attn', dt, D // HEAD)
    h = rmsnorm(x, P[f'{p}.norm2.scale'], dt)
    g = linear(h, P, f'{p}.ffn.gate_proj', dt)
    u = linear(h, P, f'{p}.ffn.up_proj', dt)
    return x + linear(mx.sigmoid(g) * g * u, P, f'{p}.ffn.down_proj', dt)


def time_mix(x, P, p, dt):
    """TimeMixBlock on [N, T, D]: depthwise conv7 -> RMSNorm -> SwiGLU proj -> GRN (over T) -> proj_out."""
    T = x.shape[1]
    w = P[f'{p}.pwconv.weight'].astype(dt)                         # [D, 1, 7]
    xp = mx.pad(x.astype(dt), [(0, 0), (3, 3), (0, 0)])
    h = sum(xp[:, j:j + T] * w[:, 0, j] for j in range(7)) + P[f'{p}.pwconv.bias'].astype(dt)
    h = linear(rmsnorm(h, P[f'{p}.norm.scale'], dt), P, f'{p}.proj', dt)
    gate, val = mx.split(h, 2, axis=-1)
    h = (mx.sigmoid(gate) * gate * val).astype(mx.float32)
    gx = safe_norm(mx.sum(h * h, axis=1, keepdims=True))
    nx = gx / (mx.mean(gx, axis=-1, keepdims=True) + 1e-6)
    h = P[f'{p}.grn.gamma'] * (h * nx) + P[f'{p}.grn.beta'] + h
    return x + linear(h, P, f'{p}.proj_out', dt)


def bs_block(x, P, p, dt, mix):
    """BSRoformerBlock on channels-last [B, T, K, D]: time axis then frequency axis."""
    B, T, K, D = x.shape
    y = x.transpose(0, 2, 1, 3).reshape(B * K, T, D)
    y = time_mix(y, P, f'{p}.time_block', dt) if mix else transformer(y, P, f'{p}.time_block', dt)
    x = y.reshape(B, K, T, D).transpose(0, 2, 1, 3)
    y = transformer(x.reshape(B * T, K, D), P, f'{p}.freq_block', dt)
    return y.reshape(B, T, K, D)


def voice_xattn(xv, live, P, dt):
    """xv [B, V, T, K, FEAT] voice-modulated features; live [B, V] bool (voice has an onset in the pre-roll or crop).
    Pre-norm transformer layers over the voice axis at (frame, band group) resolution; the result becomes a FiLM
    correction broadcast back to the group's bands. Dead voices are masked as keys (they still read the live ones)."""
    B, V, T, K, D = xv.shape
    G = XA_GROUPS
    z = xv.reshape(B, V, T, G, K // G, D).astype(mx.float32).mean(4)          # [B, V, T, G, D]
    z = z.transpose(0, 2, 3, 1, 4).reshape(B * T * G, V, D)                   # sequences of voices
    bias = mx.where(live, 0., -1e9).astype(mx.float32)                        # [B, V]
    bias = mx.repeat(bias[:, None, None, :], T * G, axis=1).reshape(B * T * G, 1, 1, V)
    h, hd = z, D // XA_HEADS
    for i in range(XATTN):
        p = f'voice.xattn.{i}'
        q, k, v = mx.split(linear(rmsnorm(h, P[f'{p}.norm1.scale'], dt), P, f'{p}.qkv', dt), 3, axis=-1)
        sp = lambda a: a.reshape(-1, V, XA_HEADS, hd).transpose(0, 2, 1, 3)
        # explicit softmax attention over the 32 voices
        sc = (sp(q) @ sp(k).swapaxes(-1, -2)).astype(mx.float32) * hd ** -.5 + bias
        o = mx.softmax(sc, axis=-1).astype(dt) @ sp(v)
        h = h + linear(o.transpose(0, 2, 1, 3).reshape(-1, V, D), P, f'{p}.proj', dt).astype(mx.float32)
        g, u = mx.split(linear(rmsnorm(h, P[f'{p}.norm2.scale'], dt), P, f'{p}.ffn', dt), 2, axis=-1)
        h = h + linear(mx.sigmoid(g) * g * u, P, f'{p}.ffn_out', dt).astype(mx.float32)
    f = linear(h, P, 'voice.xattn.out', dt)                                    # [BTG, V, 2D]
    f = f.reshape(B, T, G, V, 2 * D).transpose(0, 3, 1, 2, 4)[:, :, :, :, None]   # [B, V, T, G, 1, 2D]
    xg = xv.reshape(B, V, T, G, K // G, D)
    return (xg * (1 + f[..., :D]) + f[..., D:]).reshape(B, V, T, K, D)


def rms2d(x, scale, eps=1e-8):
    x = x.astype(mx.float32)
    rms = safe_norm(mx.sum(x * x, axis=-1, keepdims=True)) * (x.shape[-1] ** -.5)
    return x / (rms + eps) * scale.reshape(-1)


def conv1x1(x, P, name, dt):
    w = P[f'{name}.weight']
    return x.astype(dt) @ w.reshape(w.shape[0], w.shape[1]).T + P[f'{name}.bias']


def group_norm(x, w, b, groups=8, eps=1e-5):
    """GroupNorm on channels-last [B, L, C], fp32."""
    B, L, Ch = x.shape
    v = x.astype(mx.float32).reshape(B, L, groups, Ch // groups)
    mu = mx.mean(v, axis=(1, 3), keepdims=True)
    var = mx.var(v, axis=(1, 3), keepdims=True)
    return ((v - mu) * mx.rsqrt(var + eps)).reshape(B, L, Ch) * w + b


def gelu(x):
    return x * (1 + mx.erf(x * (2 ** -.5))) / 2


def conv_encoder(x, P, prefix, dils, dt):
    """x [N, L, C_in] (already transformed) -> [N, L, C]: conv5 then residual (GroupNorm 8, GELU, dilated conv3)."""
    x = mx.conv1d(x.astype(dt), P[f'{prefix}.inp.weight'].transpose(0, 2, 1), padding=2) + P[f'{prefix}.inp.bias']
    for j, d in enumerate(dils):
        h = gelu(group_norm(x, P[f'{prefix}.norms.{j}.weight'], P[f'{prefix}.norms.{j}.bias'])).astype(dt)
        x = x + mx.conv1d(h, P[f'{prefix}.convs.{j}.weight'].transpose(0, 2, 1), padding=d, dilation=d) \
            + P[f'{prefix}.convs.{j}.bias']
    return x


def cast_params(P, dt):
    return {k: (v if keep_fp32(k) or dt == mx.float32 else v.astype(dt)) for k, v in P.items()}


class Separator:
    """Voices separator. forward(P, mix, grid, opts, vtrack) with P = cast_params(fp32 params, dtype)."""

    def __init__(self, n_samples, dtype=mx.bfloat16):
        self.fe = Frontend(n_samples)
        self.dt = dtype
        self.cells = math.ceil(n_samples * COND_HZ / SR)
        self.interp = mx.array(interp_matrix(self.cells, self.fe.Tp // PATCH_T))
        self.pre = int(round(PRE_S * COND_HZ))                          # context cells before the crop
        self.interp_full = mx.array(interp_matrix(self.cells, self.fe.T))  # crop cells -> STFT frames (voice FiLM)
        self.n = n_samples

    def _run(self, fn, prefix, P, *xs):
        """fn(*xs, sub) with only the parameters under prefix."""
        sub = {k: v for k, v in P.items() if k.startswith(prefix)}
        return fn(*xs, sub)

    def features(self, mix):
        return mx.stop_gradient(self.fe.analysis(mix)[1])

    def cond(self, P, grid, opts):
        """Chart grid [B, G_CH, PRE + crop cells] (chart_inputs) and opts [B, 4] = dp, flip, mirror side 0, mirror
        side 1 -> conditioning on the block time grid [B, t, COND_CH] (compute dtype)."""
        c = conv_encoder(grid.transpose(0, 2, 1), P, 'chart', DILATIONS, self.dt)[:, self.pre:]
        o = opts.astype(mx.int32)
        e = (mx.take(P['chart.mode_emb'], o[:, 0], axis=0) + mx.take(P['chart.flip_emb'], o[:, 1], axis=0)
             + mx.take(P['chart.mirror_emb'], o[:, 2], axis=0) + mx.take(P['chart.mirror_emb'], 2 + o[:, 3], axis=0))
        c = c + e[:, None, :].astype(c.dtype)
        return (self.interp.astype(c.dtype) @ c).astype(self.dt)

    def voice_film(self, P, vtrack):
        """vtrack [B, V, V_CH, PRE + crop cells] -> per-voice FiLM for the mask head [B, V, T, 2*FEAT] and per-voice
        share of the keys mask [B, V, T] (softmax over voices, fp32)."""
        B, V, Cv, L = vtrack.shape
        v = conv_encoder(vtrack.reshape(B * V, Cv, L).transpose(0, 2, 1), P, 'voice', V_DIL, self.dt)[:, self.pre:]
        v = self.interp_full.astype(v.dtype) @ v                           # [B*V, T, 64]
        film = linear(v, P, 'voice.film', self.dt).reshape(B, V, self.fe.T, 2 * FEAT)
        gate = linear(v, P, 'voice.gate', self.dt).reshape(B, V, self.fe.T).astype(mx.float32)
        return film, gate                                                   # gate: frame logits [B, V, T]

    def film(self, P, grid, opts):
        """Chart grid -> per-block FiLM (gamma | beta) list, each [B, t, 2*DIM] in the compute dtype."""
        c = self.cond(P, grid, opts)
        return [linear(c, P, f'base.blocks.{i}.film', self.dt) for i in range(N_LAYERS)]

    def forward(self, P, mix, grid, opts, vtrack):
        """mix [B, 2, n] fp32; grid / vtrack from chart_inputs; opts [B, 4] -> voices [B, V, 2, n] fp32."""
        dt, fe = self.dt, self.fe
        film = self.film(P, grid, opts)
        feat = self.features(mix)
        x = mx.pad(feat, [(0, 0), (0, fe.Tp - fe.T), (0, 0), (0, 0)])  # [B, Tp, K, 128] fp32
        B, Tp, K, _ = x.shape
        x = self._run(lambda x, S: bs_block(x, S, 'base.pre_blocks.0', dt, True), 'base.pre_blocks.0.', P, x)
        h = x
        w = P['base.down.weight'][..., 0]                                # [576, 128, 4]
        x = x.astype(dt).reshape(B, Tp // PATCH_T, PATCH_T, K, FEAT).transpose(0, 1, 3, 2, 4)
        x = x.reshape(B, Tp // PATCH_T, K, PATCH_T * FEAT) @ w.transpose(2, 1, 0).reshape(PATCH_T * FEAT, DIM) \
            + P['base.down.bias']
        for i in range(N_LAYERS):
            x = self._run(lambda x, S, i=i: bs_block(x, S, f'base.blocks.{i}.block', dt, False),
                          f'base.blocks.{i}.block.', P, x)
            gb = film[i]                                                   # [B, t, 2*576]
            x = x * (1 + gb[..., None, :DIM]) + gb[..., None, DIM:]
        wu = P['base.up.weight'][..., 0]                                  # [576, 128, 4] (in, out, k)
        x = x.astype(dt) @ wu.transpose(0, 2, 1).reshape(DIM, PATCH_T * FEAT)
        x = x.reshape(B, Tp // PATCH_T, K, PATCH_T, FEAT).transpose(0, 1, 3, 2, 4).reshape(B, Tp, K, FEAT) \
            + P['base.up.bias']

        def fusion(x, h, S):
            z = mx.concatenate([rms2d(x, S['base.fusion.norm_dec.scale']), rms2d(h, S['base.fusion.norm_enc.scale'])], -1)
            gate, val = mx.split(conv1x1(z, S, 'base.fusion.proj_in', dt), 2, axis=-1)
            return x + conv1x1(gelu(gate) * val, S, 'base.fusion.proj_out', dt)
        x = self._run(fusion, 'base.fusion.', P, x, h)
        x = self._run(lambda x, S: bs_block(x, S, 'base.post_blocks.0', dt, True), 'base.post_blocks.0.', P, x)
        xs = x[:, :fe.T].astype(dt)                                         # [B, T, K, FEAT]
        # voice v mask = share_v(t, k) * head(x modulated by voice v's FiLM); head = the pretrained 'other' head
        vf, gate = self.voice_film(P, vtrack)                               # [B, V, T, 2*FEAT], [B, V, T]
        xv = xs[:, None] * (1 + vf[:, :, :, None, :FEAT]) + vf[:, :, :, None, FEAT:]   # [B, V, T, K, FEAT]
        xv = self._run(lambda xv, live, S: voice_xattn(xv, live, S, dt), 'voice.xattn.', P, xv,
                       (vtrack[:, :, 0].sum(-1) > 0))
        logit = gate[..., None]                                             # [B, V, T, 1]
        logit = logit + (xv @ P['voice.bgate.weight'].astype(dt).T)[..., 0].astype(mx.float32)   # band-wise share
        share = mx.softmax(logit, axis=1)                                   # over voices, per (t, k)
        mask = conv1x1(xv, P, 'base.stem_mask_heads.0', dt) * share[..., None].astype(dt)
        return fe.synthesize(feat, mask)                                    # voices [B, V, C, n]

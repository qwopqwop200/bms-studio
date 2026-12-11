"""Keysound extraction: mix + chart (note times and lanes only) -> one sound per note -> same-sound clusters.

 1. full-song inference with the voices model: 2 s windows, 75 % overlap, Hamming overlap-add -> 32 voice stems + BGM
 2. per-note clips: note j = its voice stem on [onset_j, next onset of the same voice) (capped, short fade-out)
 3. play-option test-time augmentation: the song is separated again with the lanes mirrored (and DP sides flipped);
    every note's clips are mapped back and averaged
 4. same-sound clustering: greedy leader clustering on the cosine of the clips' onset waveforms
"""
import json

import numpy as np
import mlx.core as mx
from safetensors import safe_open

from . import model as M

SR = M.SR
FORMAT = 'keysound_sep_mlx_v1'


def load_checkpoint(path):
    """Network parameters {name: np.ndarray} from the keysound checkpoint (keys 'param/<name>')."""
    with safe_open(str(path), framework='numpy') as f:
        meta = json.loads(f.metadata()['meta'])
        assert meta.get('format') == FORMAT, meta.get('format')
        return {k[6:]: f.get_tensor(k) for k in f.keys() if k.startswith('param/')}


# ------------------------------------------------------------------------------------------------ 1. inference
class Extractor:
    def __init__(self, ckpt, dtype=mx.bfloat16, batch=1):
        ck = load_checkpoint(ckpt)
        names = [n for n, _ in M.param_specs()]
        missing = [n for n in names if n not in ck]
        if missing:
            raise ValueError(f'keysound checkpoint lacks {len(missing)} parameters, e.g. {missing[0]}')
        raw = {n: np.asarray(ck[n], np.float32) for n in names}
        raw.update({k: np.asarray(v, np.float32) for k, v in ck.items()})
        self.P = M.cast_params({k: mx.array(v) for k, v in raw.items()}, dtype)
        self.n = int(round(2. * SR))
        self.sep = M.Separator(self.n, dtype)
        self.batch = batch
        self.V = M.VOICES
        # one compiled graph for the whole network (same ops, bit-identical output, fewer kernel launches). Batching
        # windows does not speed it up (the GPU is already saturated by one window) and multiplies the activation
        # memory, so windows go one at a time by default.
        self._fwd = mx.compile(lambda m, g, o, v: self.sep.forward(self.P, m, g, opts=o, vtrack=v))

    def n_windows(self, L, hop_s=.5):
        hop = int(hop_s * SR)
        return len(range(-(self.n - hop), L, hop))

    def separate(self, mix, start, slot, end, dp, hop_s=.5, log=print, progress=None):
        """mix [C, L] at SR; notes (sorted by start, slot): start / end (LN end | -1) in SR samples, slot.
        Returns voices [V, C, L], bgm [C, L], voice of every note."""
        n, V = self.n, self.V
        C, L = mix.shape
        voice = np.arange(len(start)) % V                       # rank in (start, lane) order -> voice
        hop = int(hop_s * SR)
        pre = int(round(M.PRE_S * SR))
        starts = list(range(-(n - hop), L, hop))
        win = np.hamming(n).astype(np.float32)
        out = np.zeros((V, C, L + 2 * n), np.float32)
        wsum = np.zeros(L + 2 * n, np.float32)
        off = n                                                 # out index = sample + off
        for i in range(0, len(starts), self.batch):
            s0s = starts[i:i + self.batch]
            mixes, notes, prevs = [], [], []
            for s0 in s0s:
                seg = np.zeros((C, n), np.float32)
                a, b = max(s0, 0), min(s0 + n, L)
                if b > a:
                    seg[:, a - s0:b - s0] = mix[:, a:b]
                mixes.append(seg)
                w0 = s0 - pre
                sel = np.nonzero(((start >= w0) & (start < s0 + n)) | ((start < w0) & (end > w0)))[0]
                notes.append(np.stack([start[sel] - s0, slot[sel], np.where(end[sel] >= 0, end[sel] - s0, -1),
                                       voice[sel]], 1).astype(np.int64).reshape(-1, 4))
                r0 = int(np.searchsorted(start, w0, 'left'))
                pv = np.full(V, -10 ** 9, np.int64)
                for v in range(V):
                    r = r0 - 1 - ((r0 - 1 - v) % V)
                    if r >= 0:
                        pv[v] = int(start[r]) - s0
                prevs.append(pv)
            grid, vt = M.chart_inputs(notes, np.stack(prevs), np.full(len(s0s), dp), n)
            op = getattr(self, 'opts', None)                      # play option (tta_clips); default = as charted
            opts = np.stack([np.asarray(op if op is not None else [dp, 0, 0, 0], np.int32)] * len(s0s))
            o = self._fwd(mx.array(np.stack(mixes)), mx.array(grid), mx.array(opts), mx.array(vt))
            o = np.asarray(o.astype(mx.float32))
            for j, s0 in enumerate(s0s):
                out[:, :, s0 + off:s0 + off + n] += o[j] * win
                wsum[s0 + off:s0 + off + n] += win
            if progress:
                progress(min(i + self.batch, len(starts)) / len(starts))
            if log and (i // self.batch) % 20 == 0:
                log(f'  windows {min(i + self.batch, len(starts))}/{len(starts)}')
        out = out[:, :, off:off + L]
        out /= np.maximum(wsum[off:off + L], 1e-6)          # in place: the voice stems are the largest array here
        return out, mix - out.sum(0), voice


# --------------------------------------------------------------------------------------------- 2. note clips
def note_clips(voices, start, voice, max_s=4., fade_s=.005):
    """clip j = voice stem of note j on [start_j, next onset of that voice) (<= max_s), linear fade-out."""
    V, C, L = voices.shape
    nxt = np.full(len(start), L, np.int64)
    last = {}
    for j in range(len(start) - 1, -1, -1):
        v = voice[j]
        nxt[j] = last.get(v, L)
        last[v] = start[j]
    clips, fade = [], int(fade_s * SR)
    for j in range(len(start)):
        a = int(start[j])
        b = int(min(nxt[j], a + int(max_s * SR), L))
        c = voices[voice[j], :, max(a, 0):max(b, 0)].copy()
        if c.shape[1] > fade:
            c[:, -fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        clips.append(c)
    return clips


# ---------------------------------------------------------------------------------------- 4. clustering
def head(c, n=4096):
    """mono onset head of a clip (the first n samples, zero-padded), unit norm."""
    m = c.mean(0)[:n]
    m = np.pad(m, (0, n - len(m)))
    return m / max(float(np.linalg.norm(m)), 1e-9)


def cluster(clips, thr=.9):
    """Greedy leader clustering, largest-energy clips first, on the cosine of the onset waveforms (onsets are
    sample-exact from the chart, so identical samples correlate directly)."""
    feats = np.stack([head(c) for c in clips])
    energy = np.array([float(np.square(c).sum()) for c in clips])
    order = np.argsort(-energy)
    lab = -np.ones(len(clips), np.int64)
    leaders = []
    for j in order:
        if leaders:
            sims = feats[leaders] @ feats[j]
            k = int(np.argmax(sims))
            if sims[k] >= thr:
                lab[j] = lab[leaders[k]]
                continue
        lab[j] = len(leaders)
        leaders.append(j)
    return lab


def mean_aligned(clips, idx):
    """average of clips idx aligned at their start, each sample averaged over the clips that cover it."""
    L = max(clips[j].shape[1] for j in idx)
    C = clips[idx[0]].shape[0]
    acc, cnt = np.zeros((C, L), np.float32), np.zeros(L, np.float32)
    for j in idx:
        c = clips[j]
        acc[:, :c.shape[1]] += c
        cnt[:c.shape[1]] += 1
    return acc / np.maximum(cnt, 1)


# --------------------------------------------------------------------------------------------- 3. play-option TTA
def lane_opts(dp):
    """Play options for test-time augmentation: MIRROR per side, DP FLIP -> [(slot lookup table, opts)]."""
    out = []
    for m0 in (0, 1):
        for m1 in ((0, 1) if dp else (0,)):
            for fl in ((0, 1) if dp else (0,)):
                lut = np.arange(16)
                for side, m in ((0, m0), (1, m1)):
                    if m:
                        keys = np.arange(1, 8) + side * 8
                        lut[keys] = keys[::-1]
                if fl:
                    lut = np.where(lut >= 8, lut - 8, lut + 8)
                out.append((lut, np.array([dp, fl, m0, m1], np.int64)))
    return out


def tta_passes(dp, plain=True):
    """number of separation passes tta_clips runs (the identity option is reused when the plain pass is given)."""
    return len(lane_opts(dp)) - (1 if plain else 0)


def tta_clips(ex, mix, start, slot, end, dp, plain=None, progress=None):
    """separate once per play option (notes relabelled and re-ranked in (start, slot) order), map every note's clip back,
    average per note (aligned at onset, per sample over the options that reach it) and the BGM.
    plain = (clips, bgm) of the as-charted pass, notes already in (start, slot) order: reused for the identity option
    (same opts and order -> the same separation), saving one pass."""
    acc, cnt, bg, K = None, None, None, 0
    done, total = 0, tta_passes(dp, plain is not None)
    for lut, opts in lane_opts(dp):
        ns = lut[slot]
        o = np.lexsort((ns, start))
        if plain is not None and not opts[1:].any() and np.array_equal(o, np.arange(len(o))):
            cl, bgm = plain
        else:
            ex.opts = opts
            pr = (lambda f, d=done: progress((d + f) / total)) if progress else None
            voices, bgm, voice = ex.separate(mix, start[o], ns[o], end[o], dp, log=None, progress=pr)
            done += 1
            cl = note_clips(voices, start[o], voice)
            del voices                                          # free this option's stems before the next pass
        back = [None] * len(o)
        for k, j in enumerate(o):
            back[j] = cl[k]
        if acc is None:
            acc = [c.copy() for c in back]
            cnt = [np.ones(c.shape[1], np.float32) for c in back]
        else:
            for j, c in enumerate(back):
                n = c.shape[1]
                if n > acc[j].shape[1]:
                    acc[j] = np.pad(acc[j], ((0, 0), (0, n - acc[j].shape[1])))
                    cnt[j] = np.pad(cnt[j], (0, n - len(cnt[j])))
                acc[j][:, :n] += c
                cnt[j][:n] += 1
        bg = bgm if bg is None else bg + bgm
        K += 1
    ex.opts = None
    return [a / np.maximum(c, 1) for a, c in zip(acc, cnt)], bg / K

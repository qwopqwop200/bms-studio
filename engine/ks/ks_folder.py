"""Keysounds for a song + a generated chart (run as a subprocess by make_folder_lite.py).
audio + chart notes -> voices separation (ks/sep) -> per-note clips -> same-sound clustering -> one sound file per
cluster (trimmed, 44.1 kHz) + BGM stem (mix - keys) + note -> #WAV id map (ks_map.json).
Quality check without ground truth (render-back): BGM + every note's cluster sound at its onset vs the original mix
(SDR and log-mel L1); also the same with the raw per-note clips.

notes json: {"mode": "SP"|"DP", "notes": [[t_s, lane, side, ln_len_s], ...]}  lane = 0..7 (7 = turntable), side 0/1
Usage: python ks/ks_folder.py --audio song.ogg --notes notes.json --out folder [--seconds 60] [--cluster-thr .8]"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hub  # noqa: E402
CKPT = None   # --ckpt; default: the pinned Hugging Face file (downloaded on first use)
BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def wav_id(k):   # 02.. (01 = BGM)
    k += 2
    return BASE36[k // 36] + BASE36[k % 36]


def load_audio(path, sr, seconds=0):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, r = sf.read(str(path), dtype="float32", always_2d=True)
    if seconds: x = x[:int(seconds * r)]
    if x.shape[1] == 1: x = np.repeat(x, 2, 1)
    x = x[:, :2]
    if r != sr:
        g = math.gcd(sr, r); x = resample_poly(x, sr // g, r // g, axis=0).astype(np.float32)
    return x.T.copy()   # [C, L]


def logmel(x, sr, n_fft=2048, hop=512, n_mels=80):
    import librosa
    m = librosa.feature.melspectrogram(y=x.mean(0), sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels)
    return np.log(m + 1e-6)


def sdr(est, ref):
    n = min(est.shape[-1], ref.shape[-1]); e, r = est[..., :n], ref[..., :n]
    return float(10 * np.log10((r ** 2).sum() / max(((r - e) ** 2).sum(), 1e-12)))


def render(bgm, start, sounds, L):
    out = bgm.copy()
    for s, w in zip(start, sounds):
        a = int(s); b = min(L, a + w.shape[1])
        if b > a: out[:, a:b] += w[:, :b - a]
    return out


def trim(w, sr, db=-60.):
    env = np.abs(w).max(0); thr = env.max() * 10 ** (db / 20)
    idx = np.flatnonzero(env > thr)
    end = int(idx[-1]) + int(.01 * sr) if len(idx) else 1
    w = w[:, :max(end, 1)].copy(); f = min(int(.005 * sr), w.shape[1])
    if f > 1: w[:, -f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return w


def write_audio(path, x, fmt):
    import soundfile as sf
    x = np.clip(np.asarray(x, np.float32).T, -1, 1)
    if fmt == "ogg":   # libsndfile 1.2 Vorbis segfaults on one large write -> blocks; pad very short clips
        if len(x) < 2048: x = np.pad(x, ((0, 2048 - len(x)), (0, 0)))
        with sf.SoundFile(path, "w", 44100, x.shape[1], format="OGG", subtype="VORBIS") as F:
            for i in range(0, len(x), 16384): F.write(x[i:i + 16384])
    else: sf.write(path, x, 44100, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", type=Path, required=True); ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--seconds", type=float, default=0); ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cluster-thr", type=float, default=.8)
    ap.add_argument("--fmt", choices=("ogg", "wav"), default="ogg", help="ogg (Vorbis q~.6, ~10x smaller) or 16-bit wav")
    ap.add_argument("--max-sounds", type=int, default=1290, help="#WAV ids 02..ZZ")
    ap.add_argument("--tta", type=float, default=.5, help="audio = tta*TTA + (1-tta)*plain clips (play-option TTA; cluster"
                    " labels come from the plain clips)")
    ap.add_argument("--sweep", type=float, nargs="*", default=[], help="also report the render-back of these cluster thresholds")
    ap.add_argument("--refine", type=int, default=2, help="cluster refinement rounds (reassign to cluster means); 0 = off")
    ap.add_argument("--cache", type=Path, default=None, help="npz cache of the separation")
    a = ap.parse_args()
    if a.ckpt is None:
        a.ckpt = hub.model_path("keysound.safetensors")
    from ks.sep import extract as X
    SR = X.SR
    spec = json.load(open(a.notes)); dp = int(spec["mode"] == "DP")
    mix = load_audio(a.audio, SR, a.seconds); pk = float(np.abs(mix).max())
    if pk > .99: mix *= .99 / pk
    L = mix.shape[1]
    nt = [n for n in spec["notes"] if n[0] * SR < L]
    slot = np.array([n[2] * 8 + (0 if n[1] == 7 else n[1] + 1) for n in nt], np.int64)   # separator slots: 0 scratch, 1..7 keys
    start = np.array([int(round(n[0] * SR)) for n in nt], np.int64)
    end = np.array([int(round((n[0] + n[3]) * SR)) if n[3] > 0 else -1 for n in nt], np.int64)
    o = np.lexsort((slot, start)); start, slot, end = start[o], slot[o], end[o]; nt = [nt[i] for i in o]
    t0 = time.time()
    # real progress for the app: separation passes are ~all of the run time; "@progress f" lines on stdout
    n_pass = 1 + (X.tta_passes(dp) if a.tta > 0 else 0)
    def say(f):
        print(f"@progress {min(f, 1.) * .96:.4f}", flush=True)
    if a.cache and a.cache.exists():
        z = np.load(a.cache); voices, bgm, voice = z["voices"], z["bgm"], z["voice"]
    else:
        ex = X.Extractor(a.ckpt, batch=a.batch)
        voices, bgm, voice = ex.separate(mix, start, slot, end, dp, log=None, progress=lambda f: say(f / n_pass))
        if a.cache: np.savez(a.cache, voices=voices, bgm=bgm, voice=voice)
    t_sep = time.time() - t0
    clips = X.note_clips(voices, start, voice); aud = clips
    del voices                                               # clips are copies; free the full-song stems before TTA
    if a.tta > 0:
        t1 = time.time(); tc, tbg = X.tta_clips(locals().get("ex") or X.Extractor(a.ckpt, batch=a.batch), mix, start, slot, end, dp,
                                                plain=(clips, bgm), progress=lambda f: say((1 + f * (n_pass - 1)) / n_pass))
        aud = []
        for t, p in zip(tc, clips):
            n = max(t.shape[1], p.shape[1]); w = np.zeros((p.shape[0], n), np.float32)
            w[:, :t.shape[1]] += a.tta * t; w[:, :p.shape[1]] += (1 - a.tta) * p; aud.append(w)
        bgm = a.tta * tbg + (1 - a.tta) * bgm; t_sep += time.time() - t1
    rep = {"notes": len(start), "seconds": L / SR, "sep_s": round(t_sep, 1)}
    full = render(bgm, start, clips, L)
    lm0 = logmel(mix, SR)
    rep["render_raw"] = {"sdr": sdr(full, mix), "mel_l1": float(np.abs(logmel(full, SR) - lm0).mean())}
    rep["bgm_only"] = {"sdr": sdr(bgm, mix), "mel_l1": float(np.abs(logmel(bgm, SR) - lm0).mean())}

    def build(thr):
        lab = X.cluster(clips, thr)
        if a.refine > 0:   # reassign every clip to the best cluster mean (if similar enough)
            F = np.stack([X.head(c) for c in clips])
            for _ in range(a.refine):
                ks = np.unique(lab); M = np.stack([F[lab == k].mean(0) for k in ks]); M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
                S = F @ M.T; best = S.argmax(1); ok = S[np.arange(len(F)), best] >= thr
                lab = np.unique(np.where(ok, ks[best], lab), return_inverse=True)[1]
        waves = {k: X.mean_aligned(aud, np.nonzero(lab == k)[0]) for k in np.unique(lab)}
        r = render(bgm, start, [waves[lab[j]] for j in range(len(clips))], L)
        return lab, waves, {"thr": thr, "sounds": len(waves), "sdr": sdr(r, mix), "mel_l1": float(np.abs(logmel(r, SR) - lm0).mean())}
    rep["sweep"] = [build(t)[2] for t in a.sweep]
    thr = a.cluster_thr
    lab, waves, r = build(thr)
    while r["sounds"] > a.max_sounds and thr > .3:
        thr -= .05; lab, waves, r = build(thr)
    rep["picked"] = r
    a.out.mkdir(parents=True, exist_ok=True)
    from scipy.signal import resample_poly
    ids = {}
    for i, k in enumerate(sorted(waves)):
        w = trim(waves[k], SR); w44 = resample_poly(w, 147, 160, axis=1)
        fn = f"ks_{i:04d}.{a.fmt}"; write_audio(a.out / fn, w44, a.fmt); ids[int(k)] = (wav_id(i), fn)
    write_audio(a.out / f"bgm.{a.fmt}", resample_poly(bgm, 147, 160, axis=1), a.fmt)
    json.dump({"mode": spec["mode"], "bgm": f"bgm.{a.fmt}", "wav_defs": sorted(set(ids.values())),
               "notes": [[n[0], n[1], n[2], n[3], ids[int(lab[j])][0]] for j, n in enumerate(nt)], "report": rep},
              open(a.out / "ks_map.json", "w"), indent=0)
    print(json.dumps(rep, indent=1), file=sys.stderr)
    say(1.)


if __name__ == "__main__":
    main()

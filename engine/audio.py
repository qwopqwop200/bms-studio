"""Audio input: mono 24 kHz waveform for the encoder and the log-mel frames used by the decoder's sound memory."""
import math
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 24_000          # encoder sample rate
HOP = RATE // 25       # samples per encoder memory frame (25 Hz) = 4 chart frames of 10 ms
N_MELS = 64            # sound-memory log-mel bands


def read_wave(path, start_f, frames):
    """`frames` 10 ms frames from frame `start_f` of an audio file -> (mono float32 wave at RATE, zero-padded to the
    full length; number of valid samples)."""
    with sf.SoundFile(path) as audio:
        sr = audio.samplerate
        pos = int(round(start_f * sr / 100))
        if audio.seek(pos) != pos:
            raise ValueError(f"cannot seek {path} to {pos}")
        wave = audio.read(int(math.ceil(frames * sr / 100)), dtype="float32", always_2d=True).mean(axis=1)
    if sr != RATE:
        d = gcd(RATE, sr)
        wave = resample_poly(wave, RATE // d, sr // d).astype(np.float32)
    size = frames * RATE // 100
    valid = min(len(wave), size)
    out = np.zeros(size, np.float32)
    out[:valid] = wave[:valid]
    return out, valid


def mel_frames(wave, frames, sr=RATE):
    """Mono wave -> [frames, N_MELS] float16 log-mel at a 10 ms hop (frame k = time 10 k ms)."""
    import librosa
    S = librosa.feature.melspectrogram(y=wave, sr=sr, hop_length=sr // 100, n_fft=1024, n_mels=N_MELS)
    S = np.log1p(S).T[:frames]
    out = np.zeros((frames, N_MELS), np.float16)
    out[:len(S)] = S
    return out

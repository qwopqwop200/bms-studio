# BMS Studio

Turn a song into playable BMS charts on a Mac. Drop in audio or video files (or paste links), pick the
difficulty, and BMS Studio writes a complete BMS folder: chart(s), BGM, BGA video, artwork and, optionally,
keysounds cut from the song itself.

- **Levels** on one ladder per play style: SP Starlight sr1–12, Satellite sl0–12, Stella st0–12, dy8–10 and ★★8;
  DP ☆1–11 and ★1–15. 7-key SP and 14-key DP. Several levels of one song are generated in one batch.
- **Style requests** (optional): chords, scratch, long notes, peak density, BPM gimmicks, STOP (experimental).
- **Keysounds** (optional): every note plays its own slice of the song; the BGM is the song minus the keysounds.
- Runs locally on Apple silicon (MLX). Models download automatically on first use.
- **Level estimator** for any existing `.bms` / `.bme` / `.bml` chart, usable on its own (any OS, CPU only):
  see [engine/level/README.md](engine/level/README.md).

## Requirements

- macOS 26 on Apple silicon
- Python 3.12 and the packages in `requirements.txt`
- ffmpeg on `PATH` (e.g. `brew install ffmpeg`)

## Setup

```bash
python3.12 -m venv ~/Library/Application\ Support/BMS\ Studio/venv
~/Library/Application\ Support/BMS\ Studio/venv/bin/pip install -r requirements.txt
app/make_app.sh
open "BMS Studio.app"
```

`app/make_app.sh` builds the SwiftUI app and bundles `engine/` into it. The app looks for Python in
`~/Library/Application Support/BMS Studio/venv`, then Homebrew / system Python; Settings can point it
anywhere (`BMS_STUDIO_PYTHON` and `BMS_STUDIO_ENGINE` work too).

On first launch the engine downloads the chart model (2.9 GB) into
`~/Library/Application Support/BMS Studio/models` (override with `BMS_MODEL_DIR`); the keysound model
(0.4 GB) follows the first time keysounds are requested. Downloads resume and are checked by SHA-256.

## Python

```python
import sys; sys.path.insert(0, "engine")
import generator

g = generator.Generator()
song = g.encode("song.ogg")                       # analysed once, shared by every chart of the song
charts = g.charts(song, [
    dict(mode="SP", level="★12", chord="hi"),
    dict(mode="DP", level="dpinsane★5", soflan="mid"),
])
```

See the model cards for the request options:
[bms-studio-chart](https://huggingface.co/qwopqwop/bms-studio-chart) and
[bms-studio-keysound](https://huggingface.co/qwopqwop/bms-studio-keysound).

## Notes

- Only process audio you have the rights to use, and respect the rules of the BMS events and sites
  where you share charts. Generated folders contain the full song (BGM) and video (BGA).

## License

Code: Apache License 2.0 (see `LICENSE`; third-party code and notices in `NOTICE`).
Model weights: CC BY-NC 4.0, non-commercial use only (downloaded separately, see the model cards).

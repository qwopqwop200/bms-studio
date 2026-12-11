# BMS level estimator

Give it a `.bms` / `.bme` / `.bml` chart, and it tells you how hard the chart is: one difficulty score plus the step
of a single level ladder it falls in. It runs on any OS, CPU only, in well under a second per chart.

BMS Studio uses the same estimator to measure its own charts. This folder also works on its own, without the
models, the GPU or the app.

## Install

You need Python 3.10 or newer and three packages:

```bash
pip install numpy scikit-learn==1.9.1 joblib
```

`scikit-learn` must be exactly 1.9.1, because the model files `../data/level_sp.joblib` and `../data/level_dp.joblib`
are fitted estimators saved by that version.

The estimator needs these files from this repository: the `engine/level/` folder and, from `engine/data/`,
`level_sp.joblib`, `level_dp.joblib`, `level_scale_SP.json` and `level_scale_DP.json`.

## Use

```bash
python engine/level/estimate.py "My Song [ANOTHER].bme"
```

```
My Song [ANOTHER].bme: SP sl4  (score 18.03, 2389 notes)
```

You can pass several files, or whole folders (searched recursively):

```bash
python engine/level/estimate.py ~/beatoraja/song/my_pack
```

### Options

| Option | What it does |
|---|---|
| `--windows 30` | Also scores every 30-second window (half-overlapping) and reports the hardest one. Good for charts with one hard part. |
| `--json` | Prints one JSON object per chart instead of a text line. |

Example with both:

```bash
python engine/level/estimate.py chart.bms --windows 30 --json
```

```json
{"file": "chart.bms", "mode": "SP", "notes": 2641, "score": 21.1, "level": "sl6", "hardest": {"start_s": 75.0, "score": 22.69, "level": "sl7"}}
```

A file that cannot be read gets an `error` field (JSON) or an `error:` line (text) instead of a level.

### From Python

```python
import sys
sys.path.insert(0, "engine")
from level import bms_parse, features, predict
from level.estimate import nearest

chart = bms_parse.parse_canonical("chart.bms")
score = predict.level_of(features.all_features(chart), chart["mode"])
print(chart["mode"], round(score, 2), nearest(chart["mode"], score))
```

## The scale

The score is one continuous number per play style. The ladder below shows where each named level sits on it.
`level` in the output is the step whose band holds the score: a step covers the scores from its own up to (not
including) the next step's, so on the DP ladder 9.00–9.99 is ★9. Below the first step it prints `below sr1`; past
the last step's band it prints `above ★★8`.

**SP:** Starlight sr1–sr12, Satellite sl0–sl12, Stella st0–st12, then dy8–dy10 and ★★8.

| Step | Score | Step | Score | Step | Score | Step | Score |
|---|---|---|---|---|---|---|---|
| sr1 | 0.68 | sl0 | 11.35 | st0 | 30.05 | dy8 | 44.22 |
| sr2 | 1.97 | sl1 | 12.02 | st1 | 31.56 | dy9 | 45.62 |
| sr3 | 4.13 | sl2 | 13.86 | st2 | 32.79 | dy10 | 46.87 |
| sr4 | 5.57 | sl3 | 15.47 | st3 | 33.64 | ★★8 | 49.15 |
| sr5 | 6.52 | sl4 | 17.28 | st4 | 34.38 | | |
| sr6 | 7.28 | sl5 | 19.14 | st5 | 35.10 | | |
| sr7 | 8.00 | sl6 | 20.70 | st6 | 36.22 | | |
| sr8 | 8.61 | sl7 | 22.25 | st7 | 37.23 | | |
| sr9 | 9.53 | sl8 | 23.77 | st8 | 37.84 | | |
| sr10 | 10.12 | sl9 | 25.24 | st9 | 39.03 | | |
| sr11 | 10.68 | sl10 | 26.31 | st10 | 40.36 | | |
| sr12 | 11.14 | sl11 | 27.44 | st11 | 41.71 | | |
| | | sl12 | 29.02 | st12 | 43.19 | | |

**DP:** ☆1–☆11, then ★1–★15.

| Step | Score | Step | Score | Step | Score |
|---|---|---|---|---|---|
| ☆1 | −10 | ★1 | 1 | ★9 | 9 |
| ☆2 | −9 | ★2 | 2 | ★10 | 10 |
| ☆3 | −8 | ★3 | 3 | ★11 | 11 |
| ☆4 | −7 | ★4 | 4 | ★12 | 12 |
| ☆5 | −6 | ★5 | 5 | ★13 | 13 |
| ☆6 | −5 | ★6 | 6 | ★14 | 14.01 |
| ☆7 | −4 | ★7 | 7 | ★15 | 14.74 |
| ☆8 | −3 | ★8 | 8 | | |
| ☆9 | −2 | | | | |
| ☆10 | −0.8 | | | | |
| ☆11 | 0.4 | | | | |

The full ladders, and the other tables they were built from, are in `../data/level_scale_SP.json` and
`../data/level_scale_DP.json`.

## How it works

1. **Parse** (`bms_parse.py`): reads the chart the way beatoraja does, so note times match it to the microsecond.
   - Handles `#BPM`, `#BPMxx`, `#STOP`, measure lengths, `#LNOBJ` and 5x/6x long notes.
   - A chart is DP if it has any 2P note.
2. **Measure** (`features.py`, `traits/`, `rawfeat.py`, `newfeat.py`): a few hundred statistics of the note pattern.
   Examples: density and its peaks, stamina, chords, stairs, jacks, trills, scratch, long notes, rhythm and BPM
   gimmicks. DP adds one-hand and hand-independence statistics.
3. **Predict** (`predict.py`): gradient-boosted trees, fitted on BMS charts with known table levels, map the statistics
   to the score. SP averages several models; DP averages its own set.

## Limits

- **Note pattern only:** the score comes from the notes alone. Judge rank, `#TOTAL`, gauge type and keysounds are
  not used.
- **#RANDOM:** branch 1 is always taken.
- **Ignored channels:** hidden notes (3x/4x) and mines (Dx/Ex) do not count.
- **Long notes:** LN, CN and HCN charts are all handled, but `#LNMODE` only changes a few statistics. A chart that
  plays as CN in your player may be harder than its score.
- **It is an estimate:** treat the ladder step as approximate, especially for very unusual charts (extreme
  gimmicks, very short charts). Use `--windows` when one section is much harder than the rest.
- **Not for 5/10-key or PMS:** only 7-key SP and 14-key DP charts are supported.

## License

Same license as the rest of this repository: see `LICENSE` and `NOTICE` at the top level.

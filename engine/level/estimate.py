"""Estimate the difficulty of BMS charts.

    python engine/level/estimate.py chart.bms [more.bme ...] [folder ...] [--json] [--windows 30]

For every .bms / .bme / .bml file (folders are searched recursively) it prints the play style, the difficulty score
and the nearest step of the level ladder:
    SP: sr1-sr12 (Starlight), sl0-sl12 (Satellite), st0-st12 (Stella), dy8-dy10, ★★8
    DP: ☆1-☆11, ★1-★15
--windows S also scores every S-second window and reports the hardest one (useful for charts with one hard part)."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from level import bms_parse, crop, features, predict  # noqa: E402

EXT = {".bms", ".bme", ".bml"}
_LADDER = {}


def ladder(mode):
    if mode not in _LADDER:
        d = json.loads((HERE.parent / "data" / f"level_scale_{mode}.json").read_text())
        _LADDER[mode] = [(r["level"], float(r["score"])) for r in d["ladder"]]
    return _LADDER[mode]


def nearest(mode, score):
    """Ladder step whose band contains the score: the highest step at or below it (a step covers the scores from
    its own up to the next step's). Below the first step or past the last band it says so."""
    lad = ladder(mode)
    if score < lad[0][1] - 0.5:
        return f"below {lad[0][0]}"
    last_hi = lad[-1][1] + (lad[-1][1] - lad[-2][1])
    if score >= last_hi:
        return f"above {lad[-1][0]}"
    lab = lad[0][0]
    for l_, x in lad:
        if score + 1e-9 >= x:
            lab = l_
    return lab


def score_chart(chart):
    return predict.level_of(features.all_features(chart), chart["mode"])


def hardest_window(chart, seconds):
    L = int(seconds * 1e6)
    end = max([n["time_us"] for n in chart["notes"]] + [0])
    best = None
    for t0 in range(0, max(end - L // 2, 1), L // 2):
        c = crop.crop_chart(chart, t0, L)
        if sum(n["kind"] in ("tap", "hold") for n in c["notes"]) < 10:
            continue
        s = score_chart(c)
        if math.isfinite(s) and (best is None or s > best[1]):
            best = (t0 / 1e6, s)
    return best


def files(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in EXT)
        else:
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Estimate the difficulty of BMS charts.")
    ap.add_argument("paths", nargs="+", help=".bms/.bme/.bml files or folders")
    ap.add_argument("--json", action="store_true", help="one JSON object per chart")
    ap.add_argument("--windows", type=float, metavar="SECONDS", help="also report the hardest window of this length")
    a = ap.parse_args(argv)
    for f in files(a.paths):
        try:
            ch = bms_parse.parse_canonical(f)
            if not ch["notes"]:
                raise ValueError("no playable notes")
            s = score_chart(ch)
            r = dict(file=str(f), mode=ch["mode"], notes=len(ch["notes"]), score=round(s, 2), level=nearest(ch["mode"], s))
            if a.windows:
                w = hardest_window(ch, a.windows)
                if w:
                    r["hardest"] = dict(start_s=round(w[0], 1), score=round(w[1], 2), level=nearest(ch["mode"], w[1]))
        except Exception as e:
            r = dict(file=str(f), error=f"{type(e).__name__}: {e}")
        if a.json:
            print(json.dumps(r, ensure_ascii=False))
        elif "error" in r:
            print(f"{f.name}: error: {r['error']}")
        else:
            line = f"{f.name}: {r['mode']} {r['level']}  (score {r['score']}, {r['notes']} notes)"
            if "hardest" in r:
                h = r["hardest"]
                line += f"  hardest {a.windows:g}s from {h['start_s']}s: {h['level']} ({h['score']})"
            print(line)


if __name__ == "__main__":
    main()

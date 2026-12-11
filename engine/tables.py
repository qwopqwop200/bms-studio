"""Difficulty tables: table level name -> unified difficulty score (data/level_scale_<mode>.json), and the
calibration that maps a wanted level to the level fed to the decoder."""
import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"

LEVEL_ALIASES = {"SP": {"insane": "insane2", "normal": "normal2", "★": "insane2", "☆": "normal2",
                        "insane★": "insane2", "normal☆": "normal2", "satellite": "sl", "stella": "st"},
                 "DP": {"★": "dpinsane", "☆": "dp", "dpinsane★": "dpinsane", "insane": "dpinsane", "insane★": "dpinsane",
                        "dp★": "dpinsane", "dp☆": "dp", "dpstella": "dpst", "stella": "dpst", "st": "dpst"}}


def ladder(mode):
    """[(label, score)] of the single level ladder of a mode, easiest first."""
    return [(r["level"], float(r["score"])) for r in json.loads((DATA / f"level_scale_{mode}.json").read_text())["ladder"]]


def band(score, mode):
    """Level band containing a requested ladder score: [score of that step, score of the next step). The last step
    gets a band as wide as the one before it. A score that is not a ladder step gets [score - 0.5, score + 0.5)."""
    lad = ladder(mode)
    sc = [x for _, x in lad]
    for i, x in enumerate(sc):
        if abs(x - score) < 1e-6:
            hi = sc[i + 1] if i + 1 < len(sc) else x + (x - sc[i - 1])
            return x, hi
    return score - 0.5, score + 0.5


def band_label(score, mode):
    """Ladder step whose band contains a measured score: the highest step at or below it (the first step below
    the ladder). 9.0-9.99 on a ladder with steps 9 and 10 is "9"."""
    lad = ladder(mode)
    lab = lad[0][0]
    for l_, x in lad:
        if score + 1e-9 >= x:
            lab = l_
    return lab


def level_to_score(level, mode):
    """'st3', 'sl8', 'insane★12', '★12', '☆10', 'ln14', 'dpinsane★9', 'dp☆5', 'dpst2'
    -> (unified score, table name, level) from data/level_scale_<mode>.json "table"."""
    data = json.loads((DATA / f"level_scale_{mode}.json").read_text())
    table = data["table"]
    s = re.sub(r"\s+", "", level.strip().lower().replace("*", "★"))
    for r in data.get("ladder", ()):                    # the app's single ladder: ☆5, sl3, st2 (SP); ☆5, ★12 (DP)
        if r["level"].lower() == s:
            return float(r["score"]), "ladder", r["level"]
    names = {k.lower(): k for k in table if table[k]}
    names.update({k: v for k, v in LEVEL_ALIASES[mode].items()})
    for name in sorted(names, key=len, reverse=True):  # longest table / alias prefix wins
        if s.startswith(name):
            rest = s[len(name):].lstrip("★☆_-:")
            tname = names[name]
            rows = {str(r["level"]).lower(): r["score"] for r in table[tname] if "level" in r}
            if rest in rows:
                return float(rows[rest]), tname, rest
    raise SystemExit(f"cannot resolve level {level!r} for {mode}; tables: {sorted(k for k in table if table[k])} "
                     f"(aliases: {sorted(LEVEL_ALIASES[mode])}), e.g. st3 / sl8 / insane★12 / ☆10 / dpinsane★9")


def feed_level(cal, mode, want):
    """Wanted level -> level fed to the decoder: inverse of the measured-level curve of the calibration table (the
    curve of the level band containing `want` when the table has bands)."""
    c = cal.get(mode) if cal else None
    if not c:
        return float(want)
    for b in c.get("bands", ()):
        if b["lo"] <= want < b["hi"]:
            return float(np.interp(want, b["want"], b["feed"]))
    return float(np.interp(want, c["want"], c["feed"]))

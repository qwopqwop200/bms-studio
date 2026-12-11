"""Conservative geometric staircase candidates, not a difficulty rating.

Native keys 0..6 / 8..14 are never compressed across missing lanes. Per side,
only singleton key onsets connect: exact-time chords break the chain. Adjacent
steps must be one lane apart and 0 < IOI <= 500 ms. A maximal monotone run
needs >= 4 heads; a return joins two opposite runs with >= 2 steps each
(>= 5 heads including the shared turn). Adjacent returns may overlap.
Rhythm is measured, not assumed: max/min IOI <= 1.5 is called regular.
Sorting is O(n log n); scanning, candidates and coverage are O(n).
"""
from __future__ import annotations

from collections import defaultdict
import math

MIN_MONOTONE_HEADS = 4
MIN_RETURN_LEG_STEPS = 2
MAX_GAP_US = 500_000
REGULAR_IOI_RATIO = 1.5


def _empty():
    return {"key_heads": 0, "monotone_count": 0, "return_count": 0,
            "monotone_max_heads": 0, "return_max_heads": 0,
            "monotone_max_rate_hz": 0.0, "return_max_rate_hz": 0.0,
            "monotone_coverage": 0.0, "return_coverage": 0.0,
            "candidate_coverage": 0.0, "regular_monotone_count": 0,
            "regular_return_count": 0, "irregular_candidate_count": 0,
            "candidate_max_ioi_ratio": 0.0}


def _side(groups):
    # Entries preserve chord boundaries; coverage counts actual heads.
    points = sorted(groups.items())
    weights = [len(lanes) for _, lanes in points]
    times = [t for t, _ in points]
    lanes = [next(iter(s)) if len(s) == 1 else None for _, s in points]
    result = _empty()
    result["key_heads"] = sum(weights)
    spans = {"monotone": [], "return": []}
    # Maximal same-direction runs, including shared turn vertices.
    runs = []
    start = None
    direction = 0
    for i in range(1, len(points)):
        delta = None if lanes[i] is None or lanes[i-1] is None else lanes[i]-lanes[i-1]
        valid = delta in (-1, 1) and 0 < times[i]-times[i-1] <= MAX_GAP_US
        if not valid:
            if start is not None:
                runs.append((start, i-1, direction))
            start, direction = None, 0
        elif start is None:
            start, direction = i-1, delta
        elif delta != direction:
            runs.append((start, i-1, direction))
            start, direction = i-1, delta
    if start is not None:
        runs.append((start, len(points)-1, direction))

    # Prefix bad-rhythm comparison is unnecessary: each edge is visited at
    # most three times (one monotone and up to two neighboring return spans).
    def candidate(kind, a, b):
        gaps = [times[j]-times[j-1] for j in range(a+1, b+1)]
        ratio = max(gaps) / min(gaps)
        result[kind+"_count"] += 1
        result[kind+"_max_heads"] = max(result[kind+"_max_heads"], b-a+1)
        result[kind+"_max_rate_hz"] = max(result[kind+"_max_rate_hz"],
                                            (b-a)*1_000_000/(times[b]-times[a]))
        result["candidate_max_ioi_ratio"] = max(result["candidate_max_ioi_ratio"], ratio)
        if ratio <= REGULAR_IOI_RATIO:
            result["regular_"+kind+"_count"] += 1
        else:
            result["irregular_candidate_count"] += 1
        spans[kind].append((a, b))

    previous = None
    for a, b, sign in runs:
        if b-a+1 >= MIN_MONOTONE_HEADS:
            candidate("monotone", a, b)
        if previous is not None:
            p, q, old_sign = previous
            if q == a and old_sign != sign and q-p >= MIN_RETURN_LEG_STEPS and b-a >= MIN_RETURN_LEG_STEPS:
                candidate("return", p, b)
        previous = a, b, sign

    def covered(intervals):
        changes = [0]*(len(points)+1)
        for a, b in intervals:
            changes[a] += 1
            changes[b+1] -= 1
        active = total = 0
        for i, weight in enumerate(weights):
            active += changes[i]
            if active:
                total += weight
        return total

    total = result["key_heads"]
    for kind in spans:
        result[kind+"_coverage"] = covered(spans[kind])/total if total else 0.0
    result["candidate_coverage"] = covered(spans["monotone"]+spans["return"])/total if total else 0.0
    return result


def extract(chart: dict) -> dict:
    """Return finite flat metrics; same-side geometry only, including hold heads."""
    if not isinstance(chart.get("notes"), list):
        return {"status": "unavailable", "metrics": {}, "warnings": ["notes_unavailable"]}
    groups = {0: defaultdict(set), 1: defaultdict(set)}
    skipped = 0
    for note in chart["notes"]:
        if not isinstance(note, dict):
            skipped += 1
            continue
        if note.get("control") == "scratch" or note.get("lane") in (7, 15):
            continue
        if note.get("kind", "tap") not in ("tap", "hold"):
            continue
        lane, side, time = note.get("lane"), note.get("side"), note.get("time_us")
        if (note.get("control") != "key" or type(lane) is not int or type(side) is not int
                or side not in (0, 1) or lane not in range(8*side, 8*side+7)
                or (chart.get("mode") == "SP" and side != 0)
                or type(time) not in (int, float) or not math.isfinite(time) or time < 0):
            skipped += 1
            continue
        groups[side][time].add(lane)
    sides = [_side(groups[side]) for side in (0, 1)]
    metrics = _empty()
    metrics["key_heads"] = sum(s["key_heads"] for s in sides)
    for key in metrics:
        if key == "key_heads":
            continue
        if "coverage" in key:
            metrics[key] = (sum(s[key]*s["key_heads"] for s in sides)/metrics["key_heads"]
                            if metrics["key_heads"] else 0.0)
        elif "max" in key:
            metrics[key] = max(s[key] for s in sides)
        else:
            metrics[key] = sum(s[key] for s in sides)
    for side, result in enumerate(sides):
        metrics.update({f"side{side}_{k}": v for k, v in result.items()})
    metrics.update({"threshold_min_monotone_heads": MIN_MONOTONE_HEADS,
                    "threshold_min_return_leg_steps": MIN_RETURN_LEG_STEPS,
                    "threshold_max_gap_ms": MAX_GAP_US/1000,
                    "threshold_regular_ioi_ratio": REGULAR_IOI_RATIO})
    warnings = []
    if skipped:
        warnings.append("invalid_key_heads_skipped")
    if metrics["irregular_candidate_count"]:
        warnings.append("irregular_rhythm_geometric_candidates_not_regular_stairs")
    return {"status": "partial" if skipped else "ok", "metrics": metrics, "warnings": warnings}

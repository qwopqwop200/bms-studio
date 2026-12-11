"""Deterministic temporal load descriptors, not fatigue or clear predictions.

Heuristic policy: chart-origin 1 s bins; dense means >=4, 8 or 12 attack
heads/second; rest means an uncovered gap >=1 s. Sustained windows are full
10/30 s windows sampled at integer seconds plus the final possible start.
Load = attack heads + 1 head-equivalent per occupied hold-second. This weight
is an explicit descriptive policy, not a physiologically calibrated measure.
All controls and both sides contribute; hold releases are not attack heads.
"""
from bisect import bisect_left, bisect_right
import math

BIN_SECONDS = 1.0
DENSE_NPS_THRESHOLDS = (4, 8, 12)
REST_MIN_SECONDS = 1.0
HOLD_LOAD_WEIGHT = 1.0


def extract(chart: dict) -> dict:
    """Return finite raw load, rest and temporal-concentration metrics."""
    warnings = []
    spans = []
    invalid = 0
    raw_notes = chart.get("notes")
    if not isinstance(raw_notes, list):
        return {"status": "unavailable", "metrics": {}, "warnings": ["notes unavailable"]}
    for note in raw_notes:
        try:
            t = float(note["time_us"]) / 1e6
            if not math.isfinite(t) or t < 0:
                raise ValueError
            end = t
            if note.get("kind") == "hold":
                raw_end = note.get("end_us")
                if raw_end is None:
                    invalid += 1
                else:
                    try:
                        end = float(raw_end) / 1e6
                        if not math.isfinite(end) or end < t:
                            raise ValueError
                    except (TypeError, ValueError, OverflowError):
                        invalid += 1
                        end = t
            spans.append((t, end))
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid += 1
    try:
        duration = float(chart.get("duration_us", 0)) / 1e6
        if not math.isfinite(duration) or duration < 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        duration = 0.0
        invalid += 1
    duration = max(duration, max((end for _, end in spans), default=0.0))
    if duration > 604800:
        return {"status": "unavailable", "metrics": {}, "warnings": ["duration exceeds 7-day processing limit"]}
    if invalid:
        warnings.append("invalid or missing note/timing values skipped or reduced to attack heads")
    heads = sorted(t for t, _ in spans)
    # Occupancy integral permits overlapping holds, including same-lane input.
    events = {}
    for t, end in spans:
        if end > t:
            events[t] = events.get(t, 0) + 1
            events[end] = events.get(end, 0) - 1
    knots, areas, counts = [0.0], [0.0], [0]
    area, active, previous = 0.0, 0, 0.0
    for t, delta in sorted(events.items()):
        area += (t - previous) * active
        active += delta
        knots.append(t)
        areas.append(area)
        counts.append(active)
        previous = t

    def occupied(t):
        i = bisect_right(knots, t) - 1
        return areas[i] + (t - knots[i]) * counts[i]

    def attacks(a, b):
        # Final chart boundary is closed so a final attack is not discarded.
        right = bisect_right(heads, b) if b == duration else bisect_left(heads, b)
        return right - bisect_left(heads, a)

    metrics = {
        "duration_s": duration, "attack_count": len(heads),
        "bin_seconds": BIN_SECONDS, "rest_min_seconds": REST_MIN_SECONDS,
        "hold_load_weight": HOLD_LOAD_WEIGHT,
        "hold_occupancy_seconds": occupied(duration),
        "mean_attack_nps": len(heads) / duration if duration else 0.0,
        "mean_load_per_s": (len(heads) + occupied(duration)) / duration if duration else 0.0,
    }
    active_seconds = 0.0
    longest = {threshold: 0.0 for threshold in DENSE_NPS_THRESHOLDS}
    running = dict.fromkeys(DENSE_NPS_THRESHOLDS, 0.0)
    for i in range(math.ceil(duration)):
        a, b = float(i), min(i + 1.0, duration)
        width = b - a
        count = attacks(a, b)
        occupancy = occupied(b) - occupied(a)
        if count or occupancy > 0:
            active_seconds += width
        for threshold in DENSE_NPS_THRESHOLDS:
            running[threshold] = running[threshold] + width if count / width >= threshold else 0.0
            longest[threshold] = max(longest[threshold], running[threshold])
    metrics["active_bin_fraction"] = active_seconds / duration if duration else 0.0
    for threshold in DENSE_NPS_THRESHOLDS:
        metrics[f"longest_dense_run_ge_{threshold}_nps_s"] = longest[threshold]
    for window in (10, 30):
        peak_heads = peak_load = None
        if duration >= window:
            starts = list(range(math.floor(duration - window) + 1))
            if starts[-1] != duration - window:
                starts.append(duration - window)
            peak_heads = peak_load = 0.0
            for start in starts:
                end = start + window
                n = attacks(start, end)
                peak_heads = max(peak_heads, n / window)
                peak_load = max(peak_load, (n + occupied(end) - occupied(start)) / window)
        metrics[f"sustained_{window}s_peak_attack_nps"] = peak_heads
        metrics[f"sustained_{window}s_peak_load_per_s"] = peak_load
    total_load = len(heads) + occupied(duration)
    for i, name in enumerate(("front", "middle", "back")):
        a = duration * i / 3
        b = duration if i == 2 else duration * (i + 1) / 3
        count = attacks(a, b) if duration else 0
        hold = occupied(b) - occupied(a)
        metrics[f"{name}_attack_fraction"] = count / len(heads) if heads and duration else 0.0
        metrics[f"{name}_load_fraction"] = (count + hold) / total_load if total_load and duration else 0.0
    gaps = []
    cursor = 0.0
    for t, end in sorted(spans):
        if t > cursor:
            gaps.append(t - cursor)
        cursor = max(cursor, end)
    if duration > cursor:
        gaps.append(duration - cursor)
    rests = [gap for gap in gaps if gap >= REST_MIN_SECONDS]
    metrics.update({"rest_count": len(rests), "rest_total_s": sum(rests),
                    "rest_longest_s": max(rests, default=0.0),
                    "rest_mean_s": sum(rests) / len(rests) if rests else 0.0,
                    "rest_fraction": sum(rests) / duration if duration else 0.0})
    if heads and not duration:
        warnings.append("zero-duration chart has attack heads; time-normalized metrics are zero")
    return {"status": "partial" if warnings else "ok", "metrics": metrics, "warnings": warnings}

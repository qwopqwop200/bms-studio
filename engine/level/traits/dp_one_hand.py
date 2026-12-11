"""DP side demand proxies, using native keys 0..6 and 8..14.

Sides are chart geometry, not physical finger/hand assignments. Scratch controls
are counted separately and never enter key density, chord or hold measures.
Peak windows are half-open with a full-window denominator; 10/30 second peaks
measure sustained demand, not a player stamina prediction. Concentration uses
attack-weighted dominance in occupied, origin-aligned one-second bins. Changeover
counts switches between consecutive exclusive-side onsets; bilateral rows break
runs. Neither statistic asserts a physical movement requirement.
"""
from __future__ import annotations

from collections import defaultdict
from math import isfinite

from .common import finite


def _integer(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    number = finite(value)
    return int(number) if number is not None and number == int(number) else None


def _peak_rate_us(times, width_us):
    """Exact integer-microsecond half-open windows, including duplicate heads."""
    left = best = 0
    for right, time in enumerate(times):
        while time - times[left] >= width_us:
            left += 1
        best = max(best, right - left + 1)
    return best / (width_us / 1_000_000)


def _union(intervals):
    """Length of a union of sorted half-open intervals, in seconds."""
    total = 0.0
    end = None
    for start, stop in sorted(intervals):
        if end is None or start >= end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def extract(chart: dict) -> dict:
    """Return deterministic flat DP side metrics and input quality warnings."""
    if chart.get('mode') == 'SP':
        return {'status': 'not_applicable', 'metrics': {}, 'warnings': []}
    if chart.get('mode') != 'DP':
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['DP mode is required.']}
    raw = chart.get('notes')
    if not isinstance(raw, list):
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['notes must be a list.']}
    warnings = []
    skipped = duplicates = bad_tails = 0
    sides = [[], []]
    scratches = [0, 0]
    holds = [defaultdict(list), defaultdict(list)]
    seen = set()
    endpoint = 0.0
    for note in raw:
        if not isinstance(note, dict):
            skipped += 1
            continue
        time = _integer(note.get('time_us'))
        lane = _integer(note.get('lane'))
        side = _integer(note.get('side'))
        control = note.get('control')
        kind = note.get('kind')
        if (time is None or time < 0 or side not in (0, 1)
                or control not in ('key', 'scratch') or kind not in ('tap', 'hold')
                or lane is None or (control == 'key' and lane not in range(side * 8, side * 8 + 7))
                or (control == 'scratch' and lane != side * 8 + 7)):
            skipped += 1
            continue
        identity = (time, side, lane, control)
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        start = time / 1_000_000
        endpoint = max(endpoint, start)
        end = _integer(note.get('end_us')) if kind == 'hold' else None
        if kind == 'hold':
            if end is None or end <= time:
                bad_tails += 1
            else:
                endpoint = max(endpoint, end / 1_000_000)
        if control == 'scratch':
            scratches[side] += 1
            continue
        sides[side].append((time, lane))
        if end is not None and end > time:
            holds[side][lane].append((start, end / 1_000_000))
    if skipped:
        warnings.append(f'Skipped {skipped} invalid native note heads.')
    if duplicates:
        warnings.append(f'Deduplicated {duplicates} same-lane onset heads.')
    if bad_tails:
        warnings.append(f'{bad_tails} hold heads lack valid positive tails; occupancy excludes them.')
    duration = finite(chart.get('duration_us'))
    missing_duration = duration is None or duration <= 0
    duration_s = max(endpoint, (duration or 0) / 1_000_000)
    if missing_duration and raw:
        warnings.append('Positive duration unavailable; observed endpoint used when positive.')
    metrics = {'duration_seconds': duration_s, 'skipped_head_count': skipped,
               'duplicate_head_count': duplicates, 'invalid_hold_tail_count': bad_tails}
    onset_sides = defaultdict(set)
    bins = defaultdict(lambda: [0, 0])
    counts = [len(side) for side in sides]
    for side in (0, 1):
        events = sorted(sides[side])
        times = [time for time, _ in events]
        rows = defaultdict(set)
        for time, lane in events:
            rows[time].add(lane)
            onset_sides[time].add(side)
            bins[time // 1_000_000][side] += 1
        sizes = [len(row) for row in rows.values()]
        lane_seconds = sum(_union(intervals) for intervals in holds[side].values())
        any_seconds = _union([interval for intervals in holds[side].values() for interval in intervals])
        values = {
            'key_head_count': counts[side], 'scratch_head_count': scratches[side],
            'key_nps': counts[side] / duration_s if duration_s else 0.0,
            'key_onset_count': len(rows),
            'chord_onset_count': sum(size >= 2 for size in sizes),
            'chord_onset_fraction': sum(size >= 2 for size in sizes) / len(sizes) if sizes else 0.0,
            'chord_size_peak': max(sizes, default=0),
            'hold_lane_seconds': lane_seconds,
            'hold_occupancy_mean_keys': lane_seconds / duration_s if duration_s else 0.0,
            'hold_any_fraction': any_seconds / duration_s if duration_s else 0.0,
            'key_head_share': counts[side] / sum(counts) if sum(counts) else 0.0,
        }
        for width in (0.5, 2, 10, 30):
            suffix = str(width).replace('.', 'p')
            values[f'peak_key_nps_{suffix}s'] = _peak_rate_us(times, int(width * 1_000_000))
        values['burst_to_sustained_ratio'] = (values['peak_key_nps_0p5s'] / values['peak_key_nps_10s']
                                               if values['peak_key_nps_10s'] else 0.0)
        metrics.update({f'side_{side}_{key}': value for key, value in values.items()})
    total = sum(counts)
    metrics['key_count_imbalance'] = abs(counts[0] - counts[1]) / total if total else 0.0
    metrics['one_second_dominant_key_fraction'] = sum(max(load) for load in bins.values()) / total if total else 0.0
    metrics['exclusive_side_onset_fraction'] = (sum(len(s) == 1 for s in onset_sides.values()) / len(onset_sides)
                                               if onset_sides else 0.0)
    previous = None
    changes = comparisons = 0
    for time in sorted(onset_sides):
        active = onset_sides[time]
        current = next(iter(active)) if len(active) == 1 else None
        if previous is not None and current is not None:
            comparisons += 1
            changes += current != previous
        previous = current
    metrics['exclusive_side_changeover_count'] = changes
    metrics['exclusive_side_changeover_fraction'] = changes / comparisons if comparisons else 0.0
    metrics['exclusive_side_changeover_per_second'] = changes / duration_s if duration_s else 0.0
    for key, value in metrics.items():
        if value is not None and not isfinite(value):
            metrics[key] = None
            warnings.append(f'Nonfinite metric unavailable: {key}.')
    return {'status': 'partial' if warnings else 'ok', 'metrics': metrics, 'warnings': warnings}

"""Row-onset rhythm descriptors, not a syncopation or difficulty score.

Exact simultaneous key/scratch attack heads form one row; hold tails are ignored.
Changes mean adjacent IOIs differ by >10% of the larger interval. Repetition and
Shannon entropy use 2%-wide log2 IOI bins (rounded, so boundary effects exist).
Repeated n-gram ratio is the fraction of windows whose token pattern occurs at
least twice, including overlaps. These statistics describe timing, not motifs.
Tolerated same-row beat disagreements use the minimum beat, independent of
head input order. Beat metrics require a finite consistent coordinate on EVERY row, strictly
increasing in time. Coordinates are never reconstructed from BPM or seconds.
Subdivision ratios assign rows once to the coarsest supported grid, binary
first; these describe absolute row phase, not a declared time signature.
Grid tolerance is 1e-5 beat; binary grids use denominators 1,2,4,8,16 and tuplet
candidate grids 3,6,12,24. Tuplet candidates must miss every binary grid; neither
this label nor offbeat fraction establishes true musical syncopation. Long rests
are retained in IOIs. Seconds-per-beat variation can expose BPM/STOP effects but
cannot attribute causality without a trustworthy full timing map.
"""
from __future__ import annotations

from collections import Counter
from math import floor, isfinite, log2, sqrt

from .common import finite, quantile

CHANGE_THRESHOLD = 0.10
GRID_TOLERANCE_BEAT = 1e-5
LOG_BIN_WIDTH = log2(1.02)


def _summary(values, prefix):
    out = {f'{prefix}_{name}': None for name in (
        'mean', 'median', 'p95', 'cv', 'change_ratio', 'repeat_adjacent_ratio',
        'entropy_bits', 'entropy_normalized', 'repeat_2gram_ratio',
        'repeat_3gram_ratio', 'repeat_4gram_ratio')}
    out[f'{prefix}_count'] = len(values)
    if not values:
        return out
    scale = max(values)
    scaled = [v / scale for v in values]
    mean = sum(scaled) / len(scaled)
    out[f'{prefix}_mean'] = mean * scale
    out[f'{prefix}_median'] = quantile(values, .5)
    out[f'{prefix}_p95'] = quantile(values, .95)
    out[f'{prefix}_cv'] = sqrt(sum((v - mean) ** 2 for v in scaled) / len(scaled)) / mean
    tokens = [floor(log2(v) / LOG_BIN_WIDTH + .5) for v in values]
    counts = Counter(tokens)
    entropy = -sum((count / len(tokens)) * log2(count / len(tokens)) for count in counts.values())
    out[f'{prefix}_entropy_bits'] = entropy
    out[f'{prefix}_entropy_normalized'] = entropy / log2(len(tokens)) if len(tokens) > 1 else 0.0
    if len(values) > 1:
        out[f'{prefix}_change_ratio'] = sum(abs(a - b) / max(a, b) > CHANGE_THRESHOLD
                                                  for a, b in zip(values, values[1:])) / (len(values) - 1)
        out[f'{prefix}_repeat_adjacent_ratio'] = sum(a == b for a, b in zip(tokens, tokens[1:])) / (len(tokens) - 1)
    for n in (2, 3, 4):
        windows = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
        if windows:
            counts = Counter(windows)
            out[f'{prefix}_repeat_{n}gram_ratio'] = sum(counts[w] > 1 for w in windows) / len(windows)
    return out


def _grid(beat, denominator):
    # Reducing modulo one avoids huge-coordinate integer multiplication.
    phase = beat % 1.0
    return abs(phase - round(phase * denominator) / denominator) <= GRID_TOLERANCE_BEAT


def extract(chart: dict) -> dict:
    """Extract finite flat statistics from attack heads without mutation."""
    raw = chart.get('notes')
    if not isinstance(raw, list):
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['notes must be a list.']}
    rows = {}
    rejected = 0
    for note in raw:
        if not isinstance(note, dict):
            rejected += 1
            continue
        if note.get('kind', 'tap') not in ('tap', 'hold') or note.get('control') not in ('key', 'scratch'):
            continue
        time = finite(note.get('time_us'))
        if time is None or time < 0 or time != int(time):
            rejected += 1
            continue
        rows.setdefault(time, []).append(finite(note.get('beat')))
    times = sorted(rows)
    warnings = []
    if rejected:
        warnings.append(f'Skipped {rejected} malformed attack heads.')
    metrics = {'row_count': len(times), 'rejected_attack_count': rejected,
               'change_threshold': CHANGE_THRESHOLD, 'grid_tolerance_beat': GRID_TOLERANCE_BEAT}
    intervals = [(b - a) / 1_000_000 for a, b in zip(times, times[1:])]
    # Extremely large valid integers may lose representable interval resolution.
    intervals = [v for v in intervals if isfinite(v) and v > 0]
    metrics.update(_summary(intervals, 'seconds_ioi'))
    beat_values = []
    valid_rows = 0
    for time in times:
        values = rows[time]
        if all(v is not None for v in values) and max(values) - min(values) <= GRID_TOLERANCE_BEAT:
            valid_rows += 1
            beat_values.append(min(values))
    metrics['beat_valid_row_count'] = valid_rows
    metrics['beat_row_coverage'] = valid_rows / len(times) if times else None
    beat_ok = bool(times) and valid_rows == len(times) and all(b > a for a, b in zip(beat_values, beat_values[1:]))
    beat_intervals = [b-a for a,b in zip(beat_values, beat_values[1:])] if beat_ok else []
    if not all(isfinite(v) and v > 0 for v in beat_intervals):
        beat_ok = False
        beat_intervals = []
    metrics.update(_summary(beat_intervals, 'beat_ioi'))
    grid_names = ['binary_grid_row_ratio', 'tuplet_candidate_row_ratio', 'off_grid_row_ratio', 'offbeat_row_ratio']
    metrics.update({name: None for name in grid_names})
    denominators = (1, 2, 4, 8, 16, 3, 6, 12, 24)
    metrics.update({f'grid_denominator_{d}_row_ratio': None for d in denominators})
    if beat_ok:
        binary = [any(_grid(b, d) for d in (1, 2, 4, 8, 16)) for b in beat_values]
        tuplets = [not on_binary and any(_grid(b, d) for d in (3, 6, 12, 24))
                   for b, on_binary in zip(beat_values, binary)]
        # Assign each row once to the coarsest supported grid, binary first.
        subdivision = Counter(next((d for d in denominators if _grid(b, d)), None)
                              for b in beat_values)
        for denominator in denominators:
            metrics[f'grid_denominator_{denominator}_row_ratio'] = subdivision[denominator] / len(times)
        metrics['binary_grid_row_ratio'] = sum(binary) / len(times)
        metrics['tuplet_candidate_row_ratio'] = sum(tuplets) / len(times)
        metrics['off_grid_row_ratio'] = sum(not (a or b) for a,b in zip(binary, tuplets)) / len(times)
        metrics['offbeat_row_ratio'] = sum(not _grid(b, 1) for b in beat_values) / len(times)
    effective = [s / b for s,b in zip(intervals, beat_intervals)] if beat_ok and len(intervals) == len(beat_intervals) else []
    effective = [v for v in effective if isfinite(v) and v > 0]
    metrics.update(_summary(effective, 'effective_seconds_per_beat'))
    metrics['seconds_minus_beat_cv'] = (metrics['seconds_ioi_cv'] - metrics['beat_ioi_cv']
                                         if metrics['seconds_ioi_cv'] is not None and metrics['beat_ioi_cv'] is not None else None)
    if times and not beat_ok:
        warnings.append('Beat metrics unavailable: row beats are missing, inconsistent, nonfinite, or not strictly increasing; no beats inferred.')
    if len(times) < 2:
        warnings.append('At least two distinct attack rows are required for IOI statistics.')
    for name, value in metrics.items():
        if value is not None and not isfinite(value):
            metrics[name] = None
            warnings.append(f'Nonfinite arithmetic result unavailable: {name}.')
    status = 'unavailable' if not times else 'partial' if warnings else 'ok'
    return {'status': status, 'metrics': metrics, 'warnings': warnings}

"""Simultaneous key-head structure; hold tails never create chord rows.

By default timestamps must match exactly. ``chart['chord_tolerance_us']`` may
explicitly request a precision tolerance. Groups are anchored at their first
head (no transitive chaining); this setting is never a judgement window.
Duplicate (side, lane, control) heads in a row count once. Rates use declared
chart duration, or the observed head span when duration is unavailable.
"""

from __future__ import annotations

from collections import Counter
from bisect import bisect_left
from math import isfinite


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return int(value) if isfinite(value) and value == int(value) else None
    except (ValueError, OverflowError):
        return None


def extract(chart: dict) -> dict:
    """Return flat finite chord metrics, status, and input-quality warnings."""
    warnings = []
    partial = False
    tolerance = _integer(chart.get('chord_tolerance_us', 0))
    if tolerance is None or tolerance < 0:
        tolerance = 0
        warnings.append('Invalid chord_tolerance_us; exact timestamps used.')
        partial = True
    if tolerance:
        warnings.append('Explicit precision tolerance applied to onset groups; not a judgement window.')
    raw = chart.get('notes')
    if not isinstance(raw, list):
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['notes must be a list.']}

    heads = []
    skipped = 0
    for note in raw:
        if not isinstance(note, dict):
            skipped += 1
            continue
        time = _integer(note.get('time_us'))
        lane = _integer(note.get('lane'))
        side = _integer(note.get('side'))
        control = note.get('control')
        # Native SP/DP lanes fit 0..15. Validate before subtracting spans;
        # individually finite integers can otherwise overflow float ratios.
        if (time is None or lane is None or not 0 <= lane <= 15 or side not in (0, 1)
                or control not in ('key', 'scratch')
                or note.get('kind') not in ('tap', 'hold')):
            skipped += 1
            continue
        heads.append((time, side, lane, control))
    if skipped:
        partial = True
        warnings.append(f'Skipped {skipped} malformed note heads.')
    heads.sort()
    def group_heads(selected):
        grouped = []
        for head in selected:
            if not grouped or head[0] - grouped[-1][0] > tolerance:
                grouped.append((head[0], []))
            grouped[-1][1].append(head)
        return grouped

    groups = group_heads([head for head in heads if head[3] == 'key'])
    scratch_groups = group_heads([head for head in heads if head[3] == 'scratch'])
    # Scratch events cannot shift the precision anchor of a key chord row.
    anchors = [time for time, _ in groups]
    scratch_for_row = [[] for _ in groups]
    scratch_duplicates = scratch_heads_total = matched_scratch_rows = 0
    for time, scratch_group in scratch_groups:
        unique = {(side, lane, control) for _, side, lane, control in scratch_group}
        scratch_duplicates += len(scratch_group) - len(unique)
        scratch_heads_total += len(unique)
        at = bisect_left(anchors, time)
        candidates = [i for i in (at - 1, at) if 0 <= i < len(anchors)]
        if candidates:
            nearest = min(candidates, key=lambda i: (abs(anchors[i] - time), anchors[i]))
            if abs(anchors[nearest] - time) <= tolerance:
                scratch_for_row[nearest].extend(unique)
                matched_scratch_rows += 1

    sizes = []
    spans = []
    chord_spans = []
    side_sizes = [[], []]
    scratch_rows = len(scratch_groups)
    scratch_heads = scratch_heads_total
    coincident_rows = coincident_scratch_heads = 0
    coincident_key_heads = scratch_chord_rows = 0
    duplicates = scratch_duplicates
    split_rows = both_side_chord_rows = 0
    for row_index, (_, group) in enumerate(groups):
        unique = {(side, lane, control) for _, side, lane, control in group}
        duplicates += len(group) - len(unique)
        keys = [(side, lane) for side, lane, control in unique if control == 'key']
        scratches = len(scratch_for_row[row_index])
        if not keys:
            continue
        size = len(keys)
        sizes.append(size)
        if scratches:
            coincident_rows += 1
            coincident_scratch_heads += scratches
            coincident_key_heads += size
            scratch_chord_rows += size >= 2
        row_spans = []
        counts = []
        for side in (0, 1):
            lanes = [lane for s, lane in keys if s == side]
            count = len(lanes)
            side_sizes[side].append(count)
            counts.append(count)
            if lanes:
                row_spans.append(max(lanes) - min(lanes))
                if count >= 2:
                    chord_spans.append(max(lanes) - min(lanes))
        spans.append(max(row_spans, default=0))
        split_rows += all(counts)
        both_side_chord_rows += all(count >= 2 for count in counts)

    if duplicates:
        partial = True
        warnings.append(f'Deduplicated {duplicates} repeated lane heads within onset groups.')
    key_rows = len(sizes)
    key_heads = sum(sizes)
    chord_rows = sum(size >= 2 for size in sizes)
    chord_heads = sum(size for size in sizes if size >= 2)
    duration = _integer(chart.get('duration_us'))
    if duration is None or duration <= 0:
        duration = heads[-1][0] - heads[0][0] if len(heads) >= 2 else 0
        if heads:
            warnings.append('Positive chart duration unavailable; rates use observed head span when positive.')
            partial = True
    seconds = duration / 1_000_000 if duration > 0 else None

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    def rate(count):
        return count / seconds if seconds else None

    metrics = {
        'tolerance_us': tolerance,
        'key_head_count': key_heads,
        'key_row_count': key_rows,
        'chord_row_count': chord_rows,
        'chord_head_count': chord_heads,
        'chord_row_ratio': ratio(chord_rows, key_rows),
        'chord_head_ratio': ratio(chord_heads, key_heads),
        'row_size_mean': ratio(key_heads, key_rows),
        'chord_size_mean': ratio(chord_heads, chord_rows),
        'row_size_peak': max(sizes, default=0),
        'key_rows_per_second': rate(key_rows),
        'chord_rows_per_second': rate(chord_rows),
        'rate_duration_seconds': seconds,
        'same_side_lane_span_mean': ratio(sum(spans), len(spans)),
        'same_side_lane_span_peak': max(spans, default=0),
        'same_side_chord_lane_span_mean': ratio(sum(chord_spans), len(chord_spans)),
        'scratch_head_count': scratch_heads,
        'scratch_row_count': scratch_rows,
        'scratch_key_coincident_row_count': coincident_rows,
        'scratch_key_coincident_scratch_row_count': matched_scratch_rows,
        'scratch_key_coincident_scratch_head_count': coincident_scratch_heads,
        'scratch_key_coincident_key_head_count': coincident_key_heads,
        'scratch_key_coincident_key_row_ratio': ratio(coincident_rows, key_rows),
        'scratch_key_coincident_scratch_row_ratio': ratio(matched_scratch_rows, scratch_rows),
        'scratch_key_chord_row_count': scratch_chord_rows,
        'duplicate_head_count': duplicates,
        'skipped_head_count': skipped,
    }
    distribution = Counter(sizes)
    for size in range(1, max(14, max(sizes, default=0)) + 1):
        metrics[f'row_size_{size}_count'] = distribution[size]
        metrics[f'row_size_{size}_ratio'] = ratio(distribution[size], key_rows)
    dp = chart.get('mode') == 'DP'
    metrics['dp_split_key_row_ratio'] = ratio(split_rows, key_rows) if dp else None
    metrics['dp_both_sides_chord_row_ratio'] = ratio(both_side_chord_rows, key_rows) if dp else None
    for side, loads in enumerate(side_sizes):
        count = sum(load >= 2 for load in loads)
        for name, value in {
            'chord_row_count': count,
            'chord_row_ratio': ratio(count, key_rows),
            'chord_head_count': sum(load for load in loads if load >= 2),
            'chord_rows_per_second': rate(count),
            'head_load_peak': max(loads, default=0),
            'head_load_mean': ratio(sum(loads), key_rows),
        }.items():
            metrics[f'dp_side_{side}_{name}'] = value if dp else None
    # Guard arithmetic on extreme but syntactically valid native integers.
    for name, value in metrics.items():
        try:
            valid = value is None or isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            metrics[name] = None
            partial = True
            warnings.append(f'Non-finite metric unavailable: {name}.')
    return {'status': 'partial' if partial else 'ok', 'metrics': metrics, 'warnings': warnings}

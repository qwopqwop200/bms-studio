"""DP side-rhythm descriptors, never a claim about a player's independence.

All controls and hold heads count; releases and hold occupancy do not. Unique
side onsets describe rhythm; deduplicated native lane/control heads describe
simultaneous load. Synchrony is reported both exactly and by one-to-one greedy
matching within 20 ms (a descriptor tolerance, not a judgement window).
Local IOI comparisons use fixed, chart-time 2-second bins, require two onsets
per side in a bin, and call median IOIs different above a 20% relative gap.
This is an approximate rhythm descriptor: phase-shifted identical rhythms can
be asynchronous without having different IOIs. No fingers are assigned.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from .common import finite, quantile


def _nearest_distances(source, target):
    """O(n+m) nearest opposite-side onset distances, in microseconds."""
    j = 0
    result = []
    for time in source:
        while j + 1 < len(target) and abs(target[j + 1] - time) <= abs(target[j] - time):
            j += 1
        result.append(abs(target[j] - time))
    return result


def extract(chart: dict) -> dict:
    """Return JSON-safe flat descriptors; insufficient joint data is partial."""
    if chart.get('mode') == 'SP':
        return {'status': 'not_applicable', 'metrics': {}, 'warnings': []}
    if chart.get('mode') != 'DP':
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['DP mode required.']}
    if not isinstance(chart.get('notes'), list):
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['notes must be a list.']}
    warnings = []
    heads = set()
    skipped = duplicates = 0
    for event in chart['notes']:
        if not isinstance(event, dict):
            skipped += 1
            continue
        if event.get('kind', 'tap') not in ('tap', 'hold'):
            continue
        time = finite(event.get('time_us'))
        lane = event.get('lane')
        side = event.get('side')
        control = event.get('control')
        if (time is None or time < 0 or not isinstance(side, int) or side not in (0, 1) or isinstance(side, bool)
                or control not in ('key', 'scratch') or not isinstance(lane, int)
                or isinstance(lane, bool)):
            skipped += 1
            continue
        head = (time, side, lane, control)
        duplicates += head in heads
        heads.add(head)
    loads = [Counter(), Counter()]
    for time, side, _, _ in heads:
        loads[side][time] += 1
    left, right = [sorted(load) for load in loads]
    union = sorted(set(left) | set(right))
    shared = set(left) & set(right)
    both = bool(left and right)
    count = len(left) + len(right)
    transitions = max(0, len(union) - 1)
    alternating = sum(
        (a in loads[0] and a not in loads[1] and b in loads[1] and b not in loads[0])
        or (a in loads[1] and a not in loads[0] and b in loads[0] and b not in loads[1])
        for a, b in zip(union, union[1:])
    )
    metrics = {
        'left_head_count': sum(loads[0].values()),
        'right_head_count': sum(loads[1].values()),
        'left_onset_count': len(left), 'right_onset_count': len(right),
        'union_onset_count': len(union), 'simultaneous_onset_count': len(shared),
        'exact_synchrony_fraction': 2 * len(shared) / count if both else None,
        'asynchronous_union_fraction': (len(union) - len(shared)) / len(union) if both else None,
        'alternating_transition_count': alternating,
        'alternating_transition_fraction': alternating / transitions if both and transitions else None,
        'side_onset_balance': min(len(left), len(right)) / max(len(left), len(right)) if union else None,
        'simultaneous_head_load_mean': sum(loads[0][t] + loads[1][t] for t in shared) / len(shared) if shared else (0 if both else None),
        'simultaneous_head_load_peak': max((loads[0][t] + loads[1][t] for t in shared), default=0) if both else None,
        'synchrony_tolerance_us': 20_000,
        'tolerant_synchrony_fraction': None,
        'nearest_opposite_onset_ms_mean': None,
        'nearest_opposite_onset_ms_p90': None,
        'median_ioi_relative_divergence': None,
        'local_ioi_comparable_window_count': 0,
        'local_ioi_divergent_window_fraction': None,
        'local_window_seconds': 2,
        'local_ioi_divergence_threshold': .2,
        'skipped_head_count': skipped, 'duplicate_head_count': duplicates,
    }
    if both:
        i = j = matched = 0
        while i < len(left) and j < len(right):
            if abs(left[i] - right[j]) <= 20_000:
                matched += 1
                i += 1
                j += 1
            elif left[i] < right[j]:
                i += 1
            else:
                j += 1
        metrics['tolerant_synchrony_fraction'] = 2 * matched / count
        distances = _nearest_distances(left, right) + _nearest_distances(right, left)
        metrics['nearest_opposite_onset_ms_mean'] = sum(d / 1000 / count for d in distances)
        metrics['nearest_opposite_onset_ms_p90'] = quantile([d / 1000 for d in distances], .9)
    intervals = [[b - a for a, b in zip(side, side[1:])] for side in (left, right)]
    if all(intervals):
        medians = [median(values) for values in intervals]
        metrics['median_ioi_relative_divergence'] = abs(medians[0] - medians[1]) / max(medians)
    windows = [defaultdict(list), defaultdict(list)]
    for side, times in enumerate((left, right)):
        for time in times:
            windows[side][int(time // 2_000_000)].append(time)
    divergent = comparable = 0
    for window in windows[0].keys() & windows[1].keys():
        sequences = [windows[side][window] for side in (0, 1)]
        if all(len(sequence) >= 2 for sequence in sequences):
            local = [median([b - a for a, b in zip(seq, seq[1:])]) for seq in sequences]
            comparable += 1
            divergent += abs(local[0] - local[1]) / max(local) > .2
    metrics['local_ioi_comparable_window_count'] = comparable
    if comparable:
        metrics['local_ioi_divergent_window_fraction'] = divergent / comparable
    if not union:
        warnings.append('Empty DP chart: joint rhythm descriptors unavailable.')
    elif not both:
        warnings.append('Only one side active: joint rhythm descriptors unavailable.')
    elif not all(intervals):
        warnings.append('Fewer than two distinct onsets on a side: IOI descriptors unavailable.')
    if skipped:
        warnings.append(f'Skipped {skipped} malformed note heads.')
    if duplicates:
        warnings.append(f'Deduplicated {duplicates} repeated lane/control heads.')
    for name, value in metrics.items():
        if value is not None and finite(value) is None:
            metrics[name] = None
            warnings.append(f'Non-finite metric unavailable: {name}.')
    return {'status': 'partial' if warnings else 'ok', 'metrics': metrics, 'warnings': warnings}

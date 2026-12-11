"""Time-domain scratch traits; native lanes 7/15 are selected by control.

Heads count once, including hold heads; releases never count. Rolling peaks use
half-open windows and their full 1/2/4-second denominators even on short charts.
Runs join distinct same-side onsets separated by at most 500 ms. IOI variation
uses those within-run intervals, excluding pauses. Compound proximity is a
same-side key head within +/-100 ms (inclusive). DP alternation measures adjacent
unilateral onset rows within 500 ms, not inferred platter rotation. Hold duration
is observed long-scratch exposure; no source-independent BSS claim is made.
"""
from bisect import bisect_left
import math

from .common import finite, notes, quantile

_RUN_US = 500_000
_NEAR_US = 100_000


def _peak_rate_us(times, width_us):
    """Keep half-open boundaries exact until the final per-second division."""
    left = best = 0
    for right, time in enumerate(times):
        while time - times[left] >= width_us:
            left += 1
        best = max(best, right - left + 1)
    return best / (width_us / 1_000_000)


def _run_stats(times):
    times = sorted(set(times))
    if not times:
        return 0, 0.0, []
    longest = length = 1
    start = times[0]
    span = 0.0
    intervals = []
    for previous, current in zip(times, times[1:]):
        gap = current - previous
        if gap <= _RUN_US:
            length += 1
            intervals.append(gap / 1_000_000)
        else:
            span = max(span, (previous - start) / 1_000_000)
            start, length = current, 1
        longest = max(longest, length)
    span = max(span, (times[-1] - start) / 1_000_000)
    return longest, span, intervals


def extract(chart: dict) -> dict:
    """Return flat finite metrics; DP-only fields are null outside DP."""
    warnings = []
    valid = []
    rejected = 0
    raw = chart.get('notes', []) or []
    for event in notes(chart):
        if event.get('control') not in ('key', 'scratch'):
            continue
        t = finite(event.get('time_us'))
        if t is None or t < 0 or int(t) != t:
            rejected += 1
            continue
        valid.append(event)
    # common.notes filters invalid timestamps; still report invalid attack input.
    rejected += sum(1 for e in raw if isinstance(e, dict)
                    and e.get('control') in ('key', 'scratch')
                    and e.get('kind', 'tap') in ('tap', 'hold')
                    and finite(e.get('time_us')) is None)
    scratches = [e for e in valid if e['control'] == 'scratch']
    times = [int(e['time_us']) for e in scratches]
    side_missing = sum(e.get('side') not in (0, 1) for e in scratches)
    key_times = {side: [float(e['time_us']) for e in valid
                        if e['control'] == 'key' and e.get('side') == side]
                 for side in (0, 1)}
    near = simultaneous = 0
    for e in scratches:
        keys = key_times.get(e.get('side'), [])
        t = float(e['time_us'])
        index = bisect_left(keys, t)
        simultaneous += int(index < len(keys) and keys[index] == t)
        near += int((index < len(keys) and keys[index] - t <= _NEAR_US)
                    or (index > 0 and t - keys[index - 1] <= _NEAR_US))
    durations = []
    invalid_holds = 0
    hold_count = 0
    for e in scratches:
        if e.get('kind') == 'hold':
            hold_count += 1
            end = finite(e.get('end_us'))
            if end is None or end <= float(e['time_us']):
                invalid_holds += 1
            else:
                durations.append((end - float(e['time_us'])) / 1_000_000)
    run_length = 0
    run_span = 0.0
    iois = []
    for side in (0, 1):
        length, span, intervals = _run_stats([float(e['time_us']) for e in scratches
                                             if e.get('side') == side])
        run_length, run_span = max(run_length, length), max(run_span, span)
        iois.extend(intervals)
    mean_ioi = sum(iois) / len(iois) if iois else None
    cv = (math.sqrt(sum((x - mean_ioi) ** 2 for x in iois) / len(iois)) / mean_ioi
          if mean_ioi else None)
    count = len(scratches)
    metrics = {
        'scratch_head_count': count,
        'scratch_head_ratio': count / len(valid) if valid else None,
        'scratch_onset_count': len(set(times)),
        'scratch_max_run_heads': run_length,
        'scratch_max_run_duration_s': run_span,
        'scratch_run_gap_threshold_s': _RUN_US / 1_000_000,
        'scratch_within_run_ioi_count': len(iois),
        'scratch_within_run_ioi_mean_s': mean_ioi,
        'scratch_within_run_ioi_cv': cv,
        'scratch_key_proximity_window_s': _NEAR_US / 1_000_000,
        'scratch_key_proximity_head_count': near,
        'scratch_key_proximity_ratio': near / count if count else None,
        'scratch_key_simultaneous_head_count': simultaneous,
        'scratch_key_simultaneous_ratio': simultaneous / count if count else None,
        'scratch_hold_head_count': hold_count,
        'scratch_hold_head_ratio': hold_count / count if count else None,
        'scratch_hold_valid_duration_count': len(durations),
        'scratch_hold_total_duration_s': sum(durations),
        'scratch_hold_max_duration_s': max(durations, default=0.0),
        'scratch_hold_p95_duration_s': quantile(durations, .95),
        'scratch_rejected_attack_count': rejected,
    }
    for width in (1, 2, 4):
        metrics[f'scratch_peak_heads_per_s_{width}s'] = _peak_rate_us(
            times, width * 1_000_000)
    dp_fields = ('dp_scratch_side0_heads', 'dp_scratch_side1_heads',
                 'dp_scratch_bilateral_onset_count', 'dp_scratch_bilateral_onset_ratio',
                 'dp_scratch_alternating_transition_count',
                 'dp_scratch_eligible_transition_count', 'dp_scratch_alternating_ratio')
    metrics.update(dict.fromkeys(dp_fields))
    if chart.get('mode') == 'DP':
        rows = {}
        for e in scratches:
            if e.get('side') in (0, 1):
                rows.setdefault(float(e['time_us']), set()).add(e['side'])
        ordered = sorted(rows)
        bilateral = sum(len(sides) == 2 for sides in rows.values())
        eligible = alternating = 0
        for a, b in zip(ordered, ordered[1:]):
            if b - a <= _RUN_US and len(rows[a]) == len(rows[b]) == 1:
                eligible += 1
                alternating += int(rows[a] != rows[b])
        metrics.update(dict(zip(dp_fields, (
            sum(e.get('side') == 0 for e in scratches),
            sum(e.get('side') == 1 for e in scratches), bilateral,
            bilateral / len(rows) if rows else None, alternating, eligible,
            alternating / eligible if eligible else None))))
    if rejected:
        warnings.append(f'Rejected {rejected} malformed attack timestamps.')
    if side_missing:
        warnings.append('Scratch heads missing side; side-specific compound/run/DP metrics have incomplete coverage.')
    if invalid_holds:
        warnings.append(f'{invalid_holds} scratch holds lack positive finite duration; heads retained.')
    if 'notes' not in chart or chart.get('notes') is None:
        warnings.append('Attack events unavailable.')
    status = 'unavailable' if 'notes' not in chart or chart.get('notes') is None else 'partial' if warnings else 'ok'
    # Protect serialization even for out-of-contract extreme finite inputs.
    metrics = {k: finite(v) if v is not None else None for k, v in metrics.items()}
    return {'status': status, 'metrics': metrics, 'warnings': warnings}

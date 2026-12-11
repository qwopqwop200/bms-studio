"""Same-lane key-head repetition proxies, without finger-assignment claims.

Policies are inclusive: fast physical intervals <=250 ms; beat-fast intervals
<=0.5 beat (separate, never a fallback). Runs contain >=3 attacks linked by
fast physical intervals. Anchor-like runs have an additional same-side,
other-lane key attack strictly inside their time span. Hold heads count once;
tails/releases and scratches do not count. Coverage is union of run spans over
chart duration, with no padding before/after a run. Per-lane intervals include
all positive consecutive intervals, including long gaps, to expose the policy.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import math

FAST_INTERVAL_MS = 250.0
FAST_INTERVAL_BEATS = 0.5
MIN_RUN_ATTACKS = 3


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def _union_us(spans):
    total = 0
    end = None
    for left, right in sorted(spans):
        if end is None or left > end:
            total += right - left
            end = right
        elif right > end:
            total += right - end
            end = right
    return total


def extract(chart: dict) -> dict:
    """Return finite flat metrics for key repetitions, sides, and observed lanes."""
    warnings = []
    lanes = defaultdict(dict)
    invalid = duplicates = 0
    for note in chart.get('notes', []) or []:
        if not isinstance(note, dict):
            invalid += 1
            continue
        if note.get('control') != 'key' or note.get('kind') not in ('tap', 'hold'):
            continue
        time = note.get('time_us')
        side, lane = note.get('side'), note.get('lane')
        if (not _number(time) or time < 0 or not isinstance(lane, int)
                or isinstance(lane, bool) or side not in (0, 1)):
            invalid += 1
            continue
        key = (side, lane)
        if time in lanes[key]:
            duplicates += 1
            continue
        lanes[key][time] = note.get('beat')
    if invalid:
        warnings.append('invalid_key_attacks_skipped')
    if duplicates:
        warnings.append('duplicate_same_lane_onsets_deduplicated')
    if chart.get('undefined_ln'):
        warnings.append('undefined_ln_head_interpretation_inherited')
    mode_dp = chart.get('mode') == 'DP'
    observed_max = max((max(values) for values in lanes.values()), default=0)
    duration = chart.get('duration_us')
    if not _number(duration) or duration < observed_max or duration < 0:
        duration = observed_max
        warnings.append('duration_inferred_from_last_key_attack')
    side_times = {side: sorted(t for (s, _), events in lanes.items() if s == side for t in events)
                  for side in (0, 1)}
    missing_beats = 0
    all_ms, all_beats, all_runs = [], [], []
    side_data = {side: {'ms': [], 'beats': [], 'runs': [], 'attacks': 0} for side in (0, 1)}
    metrics = {'fast_interval_threshold_ms': FAST_INTERVAL_MS,
               'fast_interval_threshold_beats': FAST_INTERVAL_BEATS,
               'minimum_run_attacks': MIN_RUN_ATTACKS,
               'duration_s': duration / 1e6,
               'duplicate_onset_count': duplicates}

    def summarize(prefix, intervals, beats, runs, count):
        metrics[prefix + 'attack_count'] = count
        metrics[prefix + 'interval_count'] = len(intervals)
        metrics[prefix + 'beat_interval_count'] = len(beats)
        for label, values in (('interval_ms', intervals), ('interval_beats', beats)):
            for name, q in (('min', 0), ('p50', .5), ('p90', .9), ('max', 1)):
                metrics[prefix + label + '_' + name] = _quantile(values, q)
        metrics[prefix + 'fast_pair_count'] = sum(v <= FAST_INTERVAL_MS for v in intervals)
        metrics[prefix + 'fast_pair_fraction'] = (sum(v <= FAST_INTERVAL_MS for v in intervals) / len(intervals)
                                                   if intervals else 0.0)
        metrics[prefix + 'beat_fast_pair_count'] = (sum(v <= FAST_INTERVAL_BEATS for v in beats)
                                                    if beats else None)
        metrics[prefix + 'fastest_repetition_hz'] = 1000 / min(intervals) if intervals else None
        for name, low, high in (('le125', 0, 125), ('125to250', 125, 250),
                                ('250to500', 250, 500), ('500to1000', 500, 1000)):
            metrics[prefix + 'interval_ms_' + name + '_count'] = sum(low < v <= high for v in intervals)
        metrics[prefix + 'interval_ms_gt1000_count'] = sum(v > 1000 for v in intervals)
        metrics[prefix + 'run_count'] = len(runs)
        metrics[prefix + 'max_run_attacks'] = max((r[2] for r in runs), default=0)
        metrics[prefix + 'run_attack_count'] = sum(r[2] for r in runs)
        metrics[prefix + 'max_run_duration_s'] = max(((r[1] - r[0]) / 1e6 for r in runs), default=0.0)
        metrics[prefix + 'run_lane_duration_s'] = sum((r[1] - r[0]) / 1e6 for r in runs)
        coverage = _union_us((r[0], r[1]) for r in runs)
        metrics[prefix + 'run_union_duration_s'] = coverage / 1e6
        metrics[prefix + 'run_time_coverage'] = coverage / duration if duration else 0.0
        metrics[prefix + 'run_attack_coverage'] = sum(r[2] for r in runs) / count if count else 0.0
        metrics[prefix + 'sustained_run_count_ge1s'] = sum(r[1] - r[0] >= 1e6 for r in runs)
        anchors = [r for r in runs if r[3] > 0]
        metrics[prefix + 'anchor_like_run_count'] = len(anchors)
        metrics[prefix + 'anchor_like_other_attack_count'] = sum(r[3] for r in anchors)
        metrics[prefix + 'anchor_like_union_duration_s'] = _union_us((r[0], r[1]) for r in anchors) / 1e6

    for (side, lane), events in sorted(lanes.items()):
        times = sorted(events)
        ms, beats, runs = [], [], []
        run_start = 0
        for i in range(1, len(times)):
            gap = (times[i] - times[i - 1]) / 1000
            ms.append(gap)
            b0, b1 = events[times[i - 1]], events[times[i]]
            if _number(b0) and _number(b1) and b1 > b0:
                beats.append(b1 - b0)
            else:
                missing_beats += 1
            if gap > FAST_INTERVAL_MS:
                if i - run_start >= MIN_RUN_ATTACKS:
                    runs.append((times[run_start], times[i - 1], i - run_start))
                run_start = i
        if len(times) - run_start >= MIN_RUN_ATTACKS:
            runs.append((times[run_start], times[-1], len(times) - run_start))
        enriched = []
        for start, end, count in runs:
            # Remove same-lane interior heads from all same-side interior heads.
            mixed = (bisect_left(side_times[side], end) - bisect_right(side_times[side], start)
                     - (count - 2))
            enriched.append((start, end, count, max(0, mixed)))
        summarize(f'side{side}_lane{lane}_', ms, beats, enriched, len(times))
        all_ms.extend(ms)
        all_beats.extend(beats)
        all_runs.extend(enriched)
        side_data[side]['ms'].extend(ms)
        side_data[side]['beats'].extend(beats)
        side_data[side]['runs'].extend(enriched)
        side_data[side]['attacks'] += len(times)
    summarize('', all_ms, all_beats, all_runs, sum(len(v) for v in lanes.values()))
    for side in (0, 1):
        data = side_data[side]
        summarize(f'side{side}_', data['ms'], data['beats'], data['runs'], data['attacks'])
        metrics[f'side{side}_applicable'] = int(side == 0 or mode_dp or bool(data['attacks']))
    metrics['beat_interval_unavailable_count'] = missing_beats
    if missing_beats:
        warnings.append('missing_or_nonincreasing_beats_physical_metrics_remain_available')
    return {'status': 'partial' if invalid or missing_beats else 'ok',
            'metrics': metrics, 'warnings': warnings}

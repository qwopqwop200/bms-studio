"""Hold constraints in seconds, with half-open [head, tail) occupancy.

Heads are attacks; only explicit ``release_required=True`` hold tails are
required releases. Tap key-up timing is unknown and never synthesized. Raw
LN/CN/HCN labels are counted without guessing an interpretation. Occupancy
uses unique (side, control, lane) identities, so malformed overlapping holds
on the same lane cannot inflate lane-seconds. Duration sums retain each hold.
"""
from collections import Counter, defaultdict
from math import isfinite


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return int(value) if isfinite(value) and value == int(value) else None
    except (ValueError, OverflowError):
        return None


def _ratio(numerator, denominator):
    try:
        return numerator / denominator
    except OverflowError:
        return None


def extract(chart: dict) -> dict:
    """Return flat hold, release, occupancy, and side constraint metrics."""
    raw = chart.get('notes')
    if not isinstance(raw, list):
        return dict(status='unavailable', metrics={}, warnings=['notes must be a list.'])
    warnings = []
    heads = defaultdict(list)
    starts, ends = defaultdict(list), defaultdict(list)
    types = Counter()
    durations = []
    hold_count = skipped = invalid = zero = required = optional = unknown = 0
    side_durations = [0, 0]
    for note in raw:
        if not isinstance(note, dict):
            skipped += 1
            continue
        t, lane, side = (_integer(note.get(k)) for k in ('time_us', 'lane', 'side'))
        control, kind = note.get('control'), note.get('kind')
        if (t is None or lane is None or side not in (0, 1)
                or control not in ('key', 'scratch') or kind not in ('tap', 'hold')):
            skipped += 1
            continue
        identity = (side, control, lane)
        heads[t].append(identity)
        if kind != 'hold':
            continue
        hold_count += 1
        ln_type = note.get('ln_type')
        types[ln_type if ln_type in ('LN', 'CN', 'HCN') else 'undefined'] += 1
        end = _integer(note.get('end_us'))
        if end is None or end < t:
            invalid += 1
            continue
        if end == t:
            zero += 1
            continue
        durations.append(end - t)
        side_durations[side] += end - t
        starts[t].append(identity)
        ends[end].append(identity)
        release = note.get('release_required')
        if release is True:
            required += 1
        elif release is False:
            optional += 1
        else:
            unknown += 1
    metrics = dict(hold_count=hold_count, valid_hold_count=len(durations),
                   malformed_hold_count=invalid, zero_duration_hold_count=zero,
                   skipped_head_count=skipped, required_release_count=required,
                   nonrequired_release_count=optional, unknown_release_count=unknown,
                   undefined_interpretation=int(bool(chart.get('undefined_ln')) or bool(types['undefined'])),
                   hold_duration_seconds_sum=_ratio(sum(durations), 1_000_000),
                   hold_duration_seconds_mean=(_ratio(sum(durations), len(durations) * 1_000_000) if durations else 0.0),
                   hold_duration_seconds_max=_ratio(max(durations, default=0), 1_000_000))
    for name in ('LN', 'CN', 'HCN', 'undefined'):
        metrics[f'raw_{name.lower()}_hold_count'] = types[name]
    active = Counter()
    lane_us = occupied_us = overlap_us = both_side_us = 0
    peak = overlap_pairs = same_lane_pairs = 0
    side_lane_us, side_occupied_us, side_peak = [0, 0], [0, 0], [0, 0]
    attack_counts = Counter()
    side_attacks = [Counter(), Counter()]
    previous = None
    timeline = sorted(set(heads) | set(ends))
    for t in timeline:
        if previous is not None:
            delta = t - previous
            lanes = len(active)
            side_lanes = [sum(k[0] == s for k in active) for s in (0, 1)]
            lane_us += lanes * delta
            occupied_us += bool(lanes) * delta
            overlap_us += (sum(active.values()) >= 2) * delta
            both_side_us += all(side_lanes) * delta
            for s in (0, 1):
                side_lane_us[s] += side_lanes[s] * delta
                side_occupied_us[s] += bool(side_lanes[s]) * delta
        # Ends precede attacks and starts: no overlap or held-lane constraint at tail.
        for identity in ends[t]:
            active[identity] -= 1
            if active[identity] == 0:
                del active[identity]
        side_held = [any(k[0] == s for k in active) for s in (0, 1)]
        for identity in heads[t]:
            s, control, _ = identity
            if active:
                attack_counts[control] += 1
            if identity in active:
                attack_counts['same_lane'] += 1
            if side_held[s]:
                side_attacks[s][control] += 1
            if side_held[1 - s]:
                side_attacks[s]['opposite_' + control] += 1
        for identity in starts[t]:
            overlap_pairs += sum(active.values())
            same_lane_pairs += active[identity]
            active[identity] += 1
        peak = max(peak, len(active))
        for s in (0, 1):
            side_peak[s] = max(side_peak[s], sum(k[0] == s for k in active))
        previous = t
    metrics.update(lane_seconds=_ratio(lane_us, 1_000_000), occupied_seconds=_ratio(occupied_us, 1_000_000),
                   overlapping_hold_seconds=_ratio(overlap_us, 1_000_000),
                   overlapping_hold_pair_count=overlap_pairs,
                   same_lane_overlapping_hold_pair_count=same_lane_pairs,
                   held_lane_count_peak=peak,
                   key_attacks_while_holding=attack_counts['key'],
                   scratch_attacks_while_holding=attack_counts['scratch'],
                   same_held_lane_attack_count=attack_counts['same_lane'])
    dp = chart.get('mode') == 'DP'
    metrics['dp_both_sides_occupied_seconds'] = _ratio(both_side_us, 1_000_000) if dp else None
    for s in (0, 1):
        values = dict(lane_seconds=_ratio(side_lane_us[s], 1_000_000),
                      occupied_seconds=_ratio(side_occupied_us[s], 1_000_000),
                      held_lane_count_peak=side_peak[s],
                      hold_duration_seconds_sum=_ratio(side_durations[s], 1_000_000))
        for control in ('key', 'scratch'):
            values[f'{control}_attacks_while_same_side_holding'] = side_attacks[s][control]
            values[f'{control}_attacks_while_opposite_side_holding'] = side_attacks[s]['opposite_' + control]
        for name, value in values.items():
            metrics[f'dp_side_{s}_{name}'] = value if dp else None
    if skipped:
        warnings.append(f'Skipped {skipped} malformed note heads.')
    if invalid or zero:
        warnings.append(f'Excluded {invalid} malformed and {zero} zero-duration holds from occupancy and release counts; heads retained.')
    if metrics['undefined_interpretation']:
        warnings.append('Undefined LN interpretation; raw hold geometry retained without inferring release requirements.')
    if unknown:
        warnings.append(f'{unknown} hold tails have unknown release requirements; no releases inferred from LN type.')
    if same_lane_pairs:
        warnings.append('Overlapping holds share a lane; lane occupancy is unioned.')
    for name, value in metrics.items():
        try:
            finite = value is None or isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            metrics[name] = None
            warnings.append(f'Non-finite metric unavailable: {name}.')
    return dict(status='partial' if warnings else 'ok', metrics=metrics, warnings=warnings)

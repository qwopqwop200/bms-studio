"""DP ordinal-position landing/span proxies, not a physical reach model.

Native keys are 0..6 and 8..14; scratches are 7/15. Key coordinates are
0..6 per side. Scratch distance is p+1 on side 0 and 7-p on side 1,
representing the conventional outside scratch, in *ordinal key steps*, not cm.
Exact-time heads form rows; hold tails and sustained occupancy are excluded.
Scratch/key gaps are adjacent-row control switches, plus simultaneous rows at
zero gap. Alternations require >=4 exclusive scratch/key rows, each gap <=250
ms. Mixed rows interrupt runs. Far scratch combinations use distance >=5.
Key-center movement compares consecutive key-bearing rows on the same side,
including rows separated by scratches. None of these infer actual hand use,
finger assignment, impossible patterns, or a calibrated difficulty score.
"""
from __future__ import annotations

from .common import finite, group_onsets, notes, quantile

RAPID_US = 250_000
FAR_STEPS = 5
MIN_ALTERNATION_ROWS = 4


def _stats(metrics, prefix, values):
    metrics[prefix + '_mean'] = sum(values) / len(values) if values else None
    metrics[prefix + '_p95'] = quantile(values, .95)
    metrics[prefix + '_max'] = max(values) if values else None


def extract(chart: dict) -> dict:
    """Return flat JSON-safe metrics for DP; SP is not_applicable.

    Missing mode is unavailable. Malformed heads are skipped with partial
    status; an empty, structurally valid DP chart is valid zero evidence.
    """
    mode = chart.get('mode')
    if mode == 'SP':
        return {'status': 'not_applicable', 'metrics': {}, 'warnings': []}
    if mode != 'DP':
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['DP mode is required.']}
    raw = chart.get('notes', [])
    if raw is None or not isinstance(raw, (list, tuple)):
        return {'status': 'unavailable', 'metrics': {}, 'warnings': ['Notes must be a sequence.']}
    valid = []
    invalid = 0
    # Validate before common.notes so invalid timestamps do not silently vanish.
    for n in raw:
        if not isinstance(n, dict):
            invalid += 1
            continue
        if n.get('kind', 'tap') not in ('tap', 'hold'):
            continue
        side, lane, control = n.get('side'), n.get('lane'), n.get('control')
        t = finite(n.get('time_us'))
        if (isinstance(side, bool) or not isinstance(side, int) or side not in (0, 1)
                or isinstance(lane, bool) or not isinstance(lane, int)
                or t is None or t < 0
                or (control == 'key' and lane not in range(8 * side, 8 * side + 7))
                or (control == 'scratch' and lane != 8 * side + 7)
                or control not in ('key', 'scratch')):
            invalid += 1
            continue
        valid.append(n)
    metrics = {'rapid_gap_threshold_ms': RAPID_US / 1000,
               'far_scratch_distance_threshold_steps': FAR_STEPS,
               'alternation_min_rows': MIN_ALTERNATION_ROWS,
               'invalid_head_count': invalid}
    for side in (0, 1):
        p = f'side{side}_'
        gaps, spans, moves, speeds = [], [], [], []
        switches = rapid = simultaneous = far = key_rows = 0
        run = run_max = run_count = run_rows = 0
        prev_t = prev_type = None
        prev_key_t = prev_center = None
        for row in group_onsets(notes({'notes': valid}, side=side)):
            # Keep integer microseconds exact before subtraction.
            # Float conversion merges adjacent timestamps above 2**53.
            raw_t = row[0]['time_us']
            t = raw_t if isinstance(raw_t, int) else float(raw_t)
            positions = {n['lane'] - 8 * side for n in row if n['control'] == 'key'}
            scratch = any(n['control'] == 'scratch' for n in row)
            row_type = 'mixed' if scratch and positions else 'scratch' if scratch else 'key'
            if positions:
                key_rows += 1
                spans.append(max(positions) - min(positions))
                center = sum(positions) / len(positions)
                if prev_center is not None:
                    distance = abs(center - prev_center)
                    moves.append(distance)
                    # Key-bearing rows have distinct times, hence positive gap.
                    speeds.append(distance * 1e6 / (t - prev_key_t))
                prev_center, prev_key_t = center, t
            if row_type == 'mixed':
                simultaneous += 1
                gaps.append(0.)
                far += any((pos + 1 if side == 0 else 7 - pos) >= FAR_STEPS
                           for pos in positions)
            switch = (prev_type in ('key', 'scratch') and row_type in ('key', 'scratch')
                      and row_type != prev_type)
            if switch:
                gap = t - prev_t
                gaps.append(gap / 1000)
                switches += 1
                rapid += gap <= RAPID_US
            linked = switch and t - prev_t <= RAPID_US
            if linked:
                run = run + 1 if run else 2
            else:
                if run >= MIN_ALTERNATION_ROWS:
                    run_count += 1
                    run_rows += run
                run_max = max(run_max, run)
                run = 0
            prev_t, prev_type = t, row_type
        if run >= MIN_ALTERNATION_ROWS:
            run_count += 1
            run_rows += run
        run_max = max(run_max, run)
        metrics.update({p + 'key_row_count': key_rows,
                        p + 'scratch_key_switch_count': switches,
                        p + 'rapid_scratch_key_switch_count': rapid,
                        p + 'simultaneous_scratch_key_row_count': simultaneous,
                        p + 'simultaneous_far_key_scratch_row_count': far,
                        p + 'rapid_alternation_run_count': run_count,
                        p + 'rapid_alternation_qualified_row_count': run_rows,
                        p + 'rapid_alternation_max_rows': run_max if run_max >= MIN_ALTERNATION_ROWS else 0})
        _stats(metrics, p + 'scratch_key_gap_ms', gaps)
        metrics[p + 'scratch_key_gap_ms_min'] = min(gaps) if gaps else None
        _stats(metrics, p + 'key_chord_span_steps', spans)
        _stats(metrics, p + 'key_center_movement_steps', moves)
        _stats(metrics, p + 'key_center_speed_steps_per_s', speeds)
    # An extremely small time delta can exceed floating range in legacy input.
    metrics = {key: finite(value) for key, value in metrics.items()}
    warnings = ['Ordinal layout proxies only; no device geometry or hand/finger assignment is modeled.']
    if invalid:
        warnings.append(f'Skipped {invalid} malformed attack heads.')
    return {'status': 'partial' if invalid else 'ok', 'metrics': metrics, 'warnings': warnings}

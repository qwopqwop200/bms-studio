"""Heuristic same-side ABAB key-head runs, including hold heads, never scratches.

A run needs >=4 consecutive side onset rows. Exactly one of its two lanes must
occur per row; extra lanes make the maximal run 'mixed', otherwise it is 'pure'.
Rows with neither/both lanes break the run. Each IOI must be <=500 ms and adjacent
IOIs must differ by <=1.5x. These are explicit descriptive heuristics, not a
rating calibration. Onsets are exact (no jitter tolerance). Mixed chords may
support several pairs, so run counts can overlap; coverage counts unique heads.

Sides have <=7 key lanes. Sorting is O(n log n); scanning is O(21*n)
per side, with O(n) storage. Unsupported larger sides are skipped with a warning
rather than permitting quadratic pair enumeration.
"""
from itertools import combinations
import math

MIN_HEADS = 4
MAX_GAP_US = 500_000
MAX_ADJACENT_IOI_RATIO = 1.5
MAX_LANES_PER_SIDE = 7


def _valid_int(value):
    return (isinstance(value, int) and not isinstance(value, bool) and value >= 0)


def extract(chart: dict) -> dict:
    """Return flat finite metrics; pair heads, not accompaniment, define coverage."""
    warnings = []
    rows_by_side = {0: {}, 1: {}}
    rejected = 0
    for note in chart.get('notes', []) or []:
        if not isinstance(note, dict):
            rejected += 1
            continue
        if note.get('control') != 'key' or note.get('kind', 'tap') not in ('tap', 'hold'):
            continue
        t, lane, side = note.get('time_us'), note.get('lane'), note.get('side')
        if not _valid_int(t) or not _valid_int(lane) or not _valid_int(side) or side not in (0, 1):
            rejected += 1
            continue
        rows_by_side[side].setdefault(t, set()).add(lane)
    if rejected:
        warnings.append(f'Rejected {rejected} malformed key heads.')
    covered = {'pure': set(), 'mixed': set()}
    all_heads = set()
    runs = {'pure': [], 'mixed': []}
    for side, mapping in rows_by_side.items():
        rows = sorted(mapping.items())
        lanes = sorted({lane for _, chord in rows for lane in chord})
        all_heads.update((side, t, lane) for t, chord in rows for lane in chord)
        if len(lanes) > MAX_LANES_PER_SIDE:
            warnings.append(f'Side {side} has more than seven key lanes; trill scan skipped.')
            continue
        for a, b in combinations(lanes, 2):
            current = []
            gaps = []

            def finish():
                if len(current) < MIN_HEADS:
                    return
                category = 'mixed' if any(len(chord) > 1 for _, _, chord in current) else 'pure'
                duration = (current[-1][0] - current[0][0]) / 1_000_000
                mean = sum(gaps) / len(gaps)
                cv = math.sqrt(sum((gap / mean - 1) ** 2 for gap in gaps) / len(gaps))
                runs[category].append((len(current), duration, (len(current) - 1) / duration, cv,
                                       current[0][0], current[-1][0]))
                covered[category].update((side, t, lane) for t, lane, _ in current)

            for t, chord in rows:
                if (a in chord) == (b in chord):
                    finish()
                    current, gaps = [], []
                    continue
                lane = a if a in chord else b
                if current:
                    gap = t - current[-1][0]
                    alternating = lane != current[-1][1]
                    regular = not gaps or max(gap, gaps[-1]) <= MAX_ADJACENT_IOI_RATIO * min(gap, gaps[-1])
                    if not alternating or gap > MAX_GAP_US or not regular:
                        finish()
                        # The previous head can begin the next regular suffix.
                        previous = current[-1]
                        current, gaps = [], []
                        if alternating and gap <= MAX_GAP_US:
                            current, gaps = [previous], []
                    if current:
                        gaps.append(gap)
                current.append((t, lane, chord))
            finish()
    total = len(all_heads)
    metrics = {
        'key_head_count': total,
        'rejected_head_count': rejected,
        'min_run_heads': MIN_HEADS,
        'max_gap_s': MAX_GAP_US / 1_000_000,
        'max_adjacent_ioi_ratio': MAX_ADJACENT_IOI_RATIO,
    }
    combined = runs['pure'] + runs['mixed']
    for category in ('pure', 'mixed', 'all'):
        values = combined if category == 'all' else runs[category]
        coverage = covered['pure'] | covered['mixed'] if category == 'all' else covered[category]
        metrics.update({
            f'{category}_run_count': len(values),
            f'{category}_covered_heads': len(coverage),
            f'{category}_head_coverage': len(coverage) / total if total else 0.0,
            f'{category}_longest_run_heads': max((v[0] for v in values), default=0),
            f'{category}_longest_run_s': max((v[1] for v in values), default=0.0),
            f'{category}_peak_head_rate_hz': max((v[2] for v in values), default=None),
            f'{category}_mean_ioi_cv': sum(v[3] for v in values) / len(values) if values else None,
        })
    warnings.append('Heuristic: >=4 heads, <=0.5 s IOI, adjacent IOI ratio <=1.5; exact onsets, same-side pairs only; mixed pair runs may overlap.')
    status = 'partial' if rejected or any('skipped' in w for w in warnings) else 'ok' if total else 'unavailable'
    return {'status': status, 'metrics': metrics, 'warnings': warnings}

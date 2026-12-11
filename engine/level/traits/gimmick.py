"""Raw timing/visibility proxies, never claims of required memorization.

BPM is the chart timing state, not an audio-tempo estimate. Scroll is measured
separately (no BPM*scroll conflation). State intervals use actual microseconds,
including STOP exposure. Equal-time records are processed in stable input order;
zero-duration intermediate states count as changes but receive no time weight.
Change burden counts attack heads in inclusive +/-0.5 s windows, once per head
for union counts; per-change peak NPS uses the fixed one-second window.
STOP count/total/max retain authored lengths of accepted timing records. The
STOP duration ratio measures their interval union inside playable exposure,
so trailing portions and overlapping declarations do not inflate the ratio.
"""
from bisect import bisect_left, bisect_right
import math

from .common import duration_s, finite, notes


def extract(chart: dict) -> dict:
    warnings = []
    duration = duration_s(chart)
    duration_us = duration * 1_000_000
    attacks = [float(n['time_us']) for n in notes(chart)
               if n.get('control') in ('key', 'scratch') and float(n['time_us']) >= 0]
    rows = []
    rejected = 0
    for row in chart.get('timing', []) or []:
        if not isinstance(row, dict):
            rejected += 1
            continue
        t = finite(row.get('time_us'))
        if t is None or t < 0 or t != int(t) or (duration > 0 and t > duration_us):
            rejected += 1
            continue
        rows.append((t, row))
    rows.sort(key=lambda item: item[0])
    metrics = {'duration_s': finite(duration), 'timing_record_count': len(rows),
               'rejected_timing_record_count': rejected}
    fields = ('bpm_min', 'bpm_max', 'bpm_time_weighted_mean', 'bpm_log2_range',
              'bpm_known_time_fraction', 'bpm_change_count', 'bpm_changes_per_minute',
              'bpm_log2_change_total', 'bpm_log2_change_max', 'stop_count',
              'stop_total_s', 'stop_max_s', 'stop_total_duration_ratio',
              'scroll_min', 'scroll_max', 'scroll_change_count',
              'scroll_changes_per_minute', 'scroll_reversal_count',
              'scroll_zero_entry_count', 'scroll_negative_time_s',
              'scroll_zero_time_s', 'scroll_known_time_fraction',
              'change_event_count', 'changes_per_minute',
              'attacks_near_change_count', 'attacks_near_change_fraction',
              'near_change_peak_nps_1s', 'active_holds_at_change_max')
    metrics.update(dict.fromkeys(fields))
    if not rows:
        return {'status': 'unavailable', 'metrics': metrics,
                'warnings': ['No usable timing records.']}
    bpm = scroll = None
    bpms, scrolls, log_changes = [], [], []
    changes = set()
    bpm_changes = scroll_changes = reversals = zero_entries = 0
    stops = []
    stop_exposure_us = 0.0
    stop_covered_end = 0.0
    weighted_bpm = bpm_time = scroll_time = negative_time = zero_time = 0.0
    for i, (t, row) in enumerate(rows):
        next_t = rows[i + 1][0] if i + 1 < len(rows) else duration_us
        dt = max(0.0, next_t - t) / 1_000_000
        new_bpm = finite(row.get('bpm'))
        new_scroll = finite(row.get('scroll'))
        stop = finite(row.get('stop_us'))
        if new_bpm is None or new_bpm <= 0:
            warnings.append('Missing/invalid BPM state; preceding known state carried forward.')
        else:
            bpms.append(new_bpm)
            if bpm is not None and new_bpm != bpm:
                bpm_changes += 1
                log_changes.append(abs(math.log2(new_bpm) - math.log2(bpm)))
                changes.add(t)
            bpm = new_bpm
        if new_scroll is None:
            warnings.append('Missing/invalid scroll state; preceding known state carried forward.')
        else:
            scrolls.append(new_scroll)
            if scroll is not None and new_scroll != scroll:
                scroll_changes += 1
                changes.add(t)
                # A direct sign crossing; transitions via zero are counted as
                # changes/zero entries, not direct reversals.
                if (new_scroll < 0 < scroll) or (scroll < 0 < new_scroll):
                    reversals += 1
                if new_scroll == 0:
                    zero_entries += 1
            elif scroll is None and new_scroll == 0:
                zero_entries += 1
            scroll = new_scroll
        if stop is None or stop < 0 or stop != int(stop):
            warnings.append('Missing/invalid stop_us; STOP aggregates may be incomplete.')
        elif stop > 0:
            stops.append(stop / 1_000_000)
            changes.add(t)
            # Rows are time-sorted. Sum each clipped interval's previously
            # uncovered suffix, preserving raw authored STOP aggregates above.
            exposure_end = min(duration_us, t + stop)
            stop_exposure_us += max(0.0, exposure_end - max(t, stop_covered_end))
            stop_covered_end = max(stop_covered_end, exposure_end)
        if bpm is not None:
            # Accumulate normalized weighted contributions to avoid BPM*us overflow.
            weighted_bpm += bpm * (dt / duration) if duration else 0
            bpm_time += dt
        if scroll is not None:
            scroll_time += dt
            negative_time += dt if scroll < 0 else 0
            zero_time += dt if scroll == 0 else 0
    if rows[0][0] > 0:
        warnings.append('Timing state before first record is unknown; no backward extrapolation.')
    if rejected:
        warnings.append('Malformed/out-of-exposure timing records rejected.')
    if not duration:
        warnings.append('No positive exposure; rates and time-weighted metrics unavailable.')
    minutes = duration / 60
    near_count = 0
    covered_end = 0
    peak = 0
    for t in sorted(changes):
        lo, hi = bisect_left(attacks, t - 500_000), bisect_right(attacks, t + 500_000)
        near_count += max(0, hi - max(lo, covered_end))
        covered_end = max(covered_end, hi)
        peak = max(peak, hi - lo)
    # Sweep holds at change instants; endpoints are [head, tail).
    hold_starts, hold_ends = [], []
    for n in notes(chart):
        end = finite(n.get('end_us'))
        start = float(n['time_us'])
        if n.get('kind') == 'hold' and n.get('control') in ('key', 'scratch') and end is not None and end > start >= 0:
            hold_starts.append(start)
            hold_ends.append(end)
    hold_starts.sort()
    hold_ends.sort()
    active_max = max((bisect_right(hold_starts, t) - bisect_right(hold_ends, t)
                      for t in changes), default=0)
    metrics.update(
        bpm_min=min(bpms) if bpms else None, bpm_max=max(bpms) if bpms else None,
        bpm_time_weighted_mean=weighted_bpm * (duration / bpm_time) if bpm_time else None,
        bpm_log2_range=math.log2(max(bpms)) - math.log2(min(bpms)) if bpms else None,
        bpm_known_time_fraction=bpm_time / duration if duration else None,
        bpm_change_count=bpm_changes, bpm_changes_per_minute=bpm_changes / minutes if minutes else None,
        bpm_log2_change_total=sum(log_changes), bpm_log2_change_max=max(log_changes, default=0),
        stop_count=len(stops), stop_total_s=sum(stops), stop_max_s=max(stops, default=0),
        stop_total_duration_ratio=stop_exposure_us / duration_us if duration_us else None,
        scroll_min=min(scrolls) if scrolls else None, scroll_max=max(scrolls) if scrolls else None,
        scroll_change_count=scroll_changes, scroll_changes_per_minute=scroll_changes / minutes if minutes else None,
        scroll_reversal_count=reversals, scroll_zero_entry_count=zero_entries,
        scroll_negative_time_s=negative_time, scroll_zero_time_s=zero_time,
        scroll_known_time_fraction=scroll_time / duration if duration else None,
        change_event_count=len(changes), changes_per_minute=len(changes) / minutes if minutes else None,
        attacks_near_change_count=near_count, attacks_near_change_fraction=near_count / len(attacks) if attacks else None,
        near_change_peak_nps_1s=peak, active_holds_at_change_max=active_max)
    warnings = list(dict.fromkeys(warnings))
    return {'status': 'partial' if warnings else 'ok',
            'metrics': {k: finite(v) if v is not None else None for k, v in metrics.items()},
            'warnings': warnings}

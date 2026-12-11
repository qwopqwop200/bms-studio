"""Crop of a chart to a time window [t0, t0 + L): notes whose head is in the window (times and beats shifted to the
window), CN press clipped at the window end, holds starting before t0 dropped; timing = the tempo state at t0 (moved to
time 0, beat 0) plus the changes inside the window; duration = L."""


def beat_at(timing, t_us):
    e = max((x for x in timing if x['time_us'] <= t_us), key=lambda x: x['time_us'], default=timing[0])
    return e['beat'] + max(0., t_us - e['time_us'] - e.get('stop_us', 0)) * e['bpm'] / 60e6, e


def crop_chart(ch, t0, L):
    t1 = t0 + L
    b0, e0 = beat_at(ch['timing'], t0)
    notes = []
    for n in ch['notes']:
        if not (t0 <= n['time_us'] < t1):
            continue
        m = dict(n); m['time_us'] = n['time_us'] - t0; m['beat'] = n['beat'] - b0
        if n['kind'] == 'hold' and n.get('end_us') is not None:
            if n['end_us'] >= t1:
                bt, _ = beat_at(ch['timing'], t1 - 1)
                m['end_us'], m['end_beat'] = t1 - 1 - t0, bt - b0
            else:
                m['end_us'] = n['end_us'] - t0; m['end_beat'] = (n['end_beat'] - b0) if n.get('end_beat') is not None else None
        notes.append(m)
    timing = [dict(e0, time_us=0, beat=0., stop_us=0)] + [dict(x, time_us=x['time_us'] - t0, beat=x['beat'] - b0)
                                                         for x in ch['timing'] if t0 < x['time_us'] < t1]
    return dict(ch, notes=notes, timing=timing, duration_us=L)

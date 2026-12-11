"""Attack density, measured separately for keys and scratches.

Only tap/hold heads with control key/scratch count. Windows are half-open
[start, start + width), so two attacks exactly one width apart never share a
window. Full non-overlapping bins start at zero; their trailing partial bin is
excluded from quantiles. Peaks slide continuously over the observed timeline.
A missing full window is null, never a padded or short-window estimate.
"""
_WINDOWS = (("0_5s", 500_000), ("2s", 2_000_000),
            ("10s", 10_000_000), ("30s", 30_000_000))
_MAX_US = (1 << 63) - 1


def _valid_us(value):
    """Bound before conversion, including for arbitrarily large Python ints."""
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and 0 <= value <= _MAX_US and int(value) == value)


def _peak(times, width, duration):
    """O(n) peak; starts constrained to [0, duration-width]."""
    left = 0
    best = 0
    # For each rightmost attack, earliest permissible start includes it;
    # discard earlier attacks separated by >= width.
    for right, time in enumerate(times):
        while left <= right and time - times[left] >= width:
            left += 1
        if time < duration:
            best = max(best, right - left + 1)
    # All included events lie inside the chart; a set with span < width can
    # always be enclosed by a full window when duration >= width.
    return best / (width / 1_000_000)


def _bin_stats(times, width, duration):
    """Sparse bin histogram avoids allocating duration/width empty bins."""
    bins = duration // width
    end = bins * width
    counts = {}
    for t in times:
        if t < end:
            index = t // width
            counts[index] = counts.get(index, 0) + 1
    nonzero = sorted(counts.values())
    zero_count = bins - len(nonzero)
    scale = width / 1_000_000

    def at(index):
        return 0 if index < zero_count else nonzero[index - zero_count]

    def q(frac):
        pos = (bins - 1) * frac
        lo = int(pos)
        hi = min(lo + 1, bins - 1)
        return (at(lo) + (at(hi) - at(lo)) * (pos - lo)) / scale

    return bins, sum(nonzero) / bins / scale, q(.5), q(.9), q(.95)


def extract(chart: dict) -> dict:
    """Return finite flat metrics with status and explicit coverage warnings."""
    warnings = []
    channels = {"key": [], "scratch": []}
    rejected = 0
    for note in chart.get("notes", []) or []:
        if not isinstance(note, dict):
            rejected += 1
            continue
        control = note.get("control")
        if not isinstance(control, str):
            rejected += 1
            continue
        if control not in channels or note.get("kind") not in ("tap", "hold"):
            continue
        time = note.get("time_us")
        if not _valid_us(time):
            rejected += 1
            continue
        channels[note["control"]].append(int(time))
    for times in channels.values():
        times.sort()
    channels["all"] = sorted(channels["key"] + channels["scratch"])
    last = channels["all"][-1] if channels["all"] else None
    raw_duration = chart.get("duration_us")
    valid_duration = _valid_us(raw_duration)
    duration = int(raw_duration) if valid_duration else 0
    if not valid_duration:
        warnings.append("Missing/invalid duration_us; exposure inferred from attack heads.")
    # A head exactly at the nominal endpoint needs one microsecond of exposure
    # for the half-open timeline. Holds' tails never enter density counts.
    if last is not None and last >= duration:
        if last > duration and valid_duration:
            warnings.append("Attack after duration_us; exposure extended to include it.")
        duration = last + 1
    seconds = duration / 1_000_000
    metrics = {"duration_s": seconds, "declared_duration_s": raw_duration / 1_000_000 if valid_duration else None,
               "attack_span_s": (last - channels["all"][0]) / 1_000_000 if last is not None else None,
               "rejected_attack_count": rejected}
    short = []
    for name, times in channels.items():
        count = len(times)
        rows = len(set(times))
        mean = count / seconds if seconds else None
        metrics.update({f"{name}_attack_count": count, f"{name}_row_count": rows,
                        f"{name}_mean_nps": mean,
                        f"{name}_row_rate": rows / seconds if seconds else None,
                        f"{name}_notes_per_row": count / rows if rows else None})
        for label, width in _WINDOWS:
            prefix = f"{name}_{label}"
            full = duration >= width
            peak = _peak(times, width, duration) if full else None
            stats = _bin_stats(times, width, duration) if full else (0, None, None, None, None)
            metrics[f"{name}_peak_nps_{label}"] = peak
            metrics[f"{prefix}_full_window_count"] = stats[0]
            for field, value in zip(("window_mean_nps", "window_p50_nps", "window_p90_nps", "window_p95_nps"), stats[1:]):
                metrics[f"{prefix}_{field}"] = value
            metrics[f"{prefix}_burst_to_mean_ratio"] = peak / mean if peak is not None and mean else None
            if not full and name == "all":
                short.append(label)
        a = metrics[f"{name}_peak_nps_0_5s"]
        b = metrics[f"{name}_peak_nps_10s"]
        metrics[f"{name}_burst_0_5s_to_10s_ratio"] = a / b if a is not None and b else None
    if short:
        warnings.append("Insufficient exposure for full windows: " + ", ".join(short) + "; those metrics are null.")
    if rejected:
        warnings.append(f"Rejected {rejected} malformed attack records.")
    status = "unavailable" if not channels["all"] and not valid_duration else "partial" if warnings else "ok"
    return {"status": status, "metrics": metrics, "warnings": warnings}

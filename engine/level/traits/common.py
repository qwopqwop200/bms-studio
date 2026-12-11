"""Small, deterministic utilities for chart attack events.

Hold heads are attacks; tails/releases are never attacks. Missing optional beat
coordinates have no effect on these time-based operations. Inputs are not mutated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Integral
from typing import Any


def finite(value: Any) -> float | None:
    """Return a finite float or None (including for bools and invalid values)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _time_us(value: Any) -> int | float | None:
    """Validate timestamps without rounding integer microseconds."""
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    return finite(value)


def _attacks(events: Iterable[dict]) -> list[dict]:
    return sorted(
        (event for event in events
         if isinstance(event, Mapping)
         and event.get("kind", "tap") in ("tap", "hold")
         and _time_us(event.get("time_us")) is not None),
        key=lambda event: _time_us(event["time_us"]),
    )


def notes(chart: dict, control: str | None = None,
          side: int | None = None) -> list[dict]:
    """Return time-sorted attack heads, optionally filtered by control and side.

    Missing kinds are treated as taps for minimal legacy input. Explicit tail,
    release, mine and timing records are excluded. Invalid timestamps are skipped.
    Simultaneous attacks retain input order and remain separate events.
    """
    raw = chart.get("notes", []) or []
    return [event for event in _attacks(raw)
            if (control is None or event.get("control") == control)
            and (side is None or event.get("side") == side)]


def quantile(values: Iterable[float], q: float) -> float | None:
    """Linear sample quantile, ignoring invalid values; empty input yields None."""
    probability = finite(q)
    if probability is None or not 0 <= probability <= 1:
        raise ValueError("q must be finite and between zero and one")
    ordered = sorted(v for value in values if (v := finite(value)) is not None)
    if not ordered:
        return None
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    # Weighted interpolation avoids overflow in upper - lower for large values.
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def group_onsets(events: Iterable[dict], tolerance_us: float = 0) -> list[list[dict]]:
    """Group sorted attack heads within tolerance of each group's first onset.

    Tolerance is inclusive and nonnegative. Anchoring to the first attack avoids
    transitive chaining that could merge arbitrarily long runs into one chord.
    Empty/invalid-only input yields []. Beat values are not required.
    """
    tolerance = _time_us(tolerance_us)
    if tolerance is None or tolerance < 0:
        raise ValueError("tolerance_us must be finite and nonnegative")
    groups: list[list[dict]] = []
    for event in _attacks(events):
        if not groups or _time_us(event["time_us"]) - _time_us(groups[-1][0]["time_us"]) > tolerance:
            groups.append([event])
        else:
            groups[-1].append(event)
    return groups


def duration_s(chart: dict) -> float:
    """Nonnegative chart endpoint in seconds, including valid hold tails.

    Uses the maximum of declared duration and observed endpoints. An empty chart
    with no usable declared duration yields zero; no beat coordinates are needed.
    """
    duration = max(0.0, finite(chart.get("duration_us")) or 0.0)
    for event in notes(chart):
        duration = max(duration, float(event["time_us"]))
        if event.get("kind") == "hold":
            end = finite(event.get("end_us"))
            if end is not None and end >= float(event["time_us"]):
                duration = max(duration, end)
    return duration / 1_000_000

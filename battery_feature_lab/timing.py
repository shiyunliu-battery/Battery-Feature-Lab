"""Tester step origins and the time represented by each logged sample."""

from __future__ import annotations

from decimal import Decimal
from itertools import pairwise

import numpy as np
import polars as pl


def recorded_difference(later: float, earlier: float) -> float:
    """``later - earlier`` in decimal, so two recorded values keep their written precision.

    A float's shortest repr is the number as read from the export (3600.0008, 0.024951). Subtracting
    the doubles instead gives binary noise such as 10.001200000000154 for a step time of 10.0012 s.
    """
    return float(Decimal(repr(float(later))) - Decimal(repr(float(earlier))))


def recorded_median(values) -> float:
    """Median of recorded values: the middle value, or the exact decimal mean of the two middle values.

    Missing (non-finite) readings are skipped, as ``np.nanmedian`` does; none left gives NaN.
    """
    ordered = np.sort(np.asarray(values, dtype=float))
    ordered = ordered[np.isfinite(ordered)]
    if not ordered.size:
        return float("nan")
    middle = ordered.size // 2
    if ordered.size % 2:
        return float(ordered[middle])
    return float((Decimal(repr(float(ordered[middle - 1]))) + Decimal(repr(float(ordered[middle])))) / 2)


def recorded_interval_median(times) -> float | None:
    """Median positive interval between consecutive recorded times, kept to the times' written precision."""
    t = np.asarray(times, dtype=float)
    gaps = np.diff(t)
    positive = np.flatnonzero(np.isfinite(gaps) & (gaps > 0))
    if not positive.size:
        return None
    order = positive[np.argsort(gaps[positive], kind="stable")]
    middle = order.size // 2
    pick = [order[middle]] if order.size % 2 else [order[middle - 1], order[middle]]
    exact = [Decimal(repr(float(t[i + 1]))) - Decimal(repr(float(t[i]))) for i in pick]
    return float(sum(exact) / len(exact))


def step_clock_duration(step_time, time, a0: int, b0: int) -> float | None:
    """Accept a clock only if the whole step advances with test time and starts inside the gap."""
    if step_time is None or b0 <= a0:
        return None
    elapsed = step_time[a0:b0]
    stamps = time[a0:b0]
    origins = stamps - elapsed
    if (not np.all(np.isfinite(origins)) or elapsed[0] < 0 or np.any(np.diff(elapsed) < 0)
            or np.any(np.diff(stamps) < 0) or np.ptp(origins) > 0.02):
        return None
    previous = time[a0 - 1] if a0 else 0.0
    if not np.isfinite(previous) or origins[0] < previous - 0.02:
        return None
    return float(elapsed[-1])


def step_support(frame: pl.DataFrame) -> tuple[np.ndarray, dict[int, float | None]]:
    """One left edge per sample plus the observed file end. Never move a current-only split.

    The clock map is keyed by the first row of each source step. A rejected clock
    leaves its boundary at the first sample. Rows and measured times stay intact.
    """
    t = frame["test_time_s"].cast(pl.Float64).to_numpy()
    edges = np.r_[t, t[-1:]]
    clocks = {}
    clock = next((k for k in ("step_time_s", "raw:t-Step[s]") if k in frame.columns), None)
    if not clock or "step_index" not in frame.columns or not len(t):
        return edges, clocks
    elapsed = frame[clock].cast(pl.Float64, strict=False).to_numpy()
    step = frame["step_index"].cast(pl.Float64, strict=False).to_numpy()
    changed = step[1:] != step[:-1]
    if "cycle_index" in frame.columns:
        cycles = frame["cycle_index"].cast(pl.Float64, strict=False).to_numpy()
        changed |= np.isfinite(cycles[1:]) & np.isfinite(cycles[:-1]) & (cycles[1:] != cycles[:-1])
    for start, end in pairwise(np.r_[0, np.flatnonzero(changed) + 1, len(t)]):
        if not np.isfinite(step[start]) or step[start] < 0 or (start and not np.isfinite(step[start - 1])):
            clocks[start] = None
            continue
        clocks[start] = step_clock_duration(elapsed, t, start, end)
        if clocks[start] is not None:
            previous = t[start - 1] if start else 0.0
            edges[start] = min(t[start], max(previous, recorded_difference(t[start], elapsed[start])))
    return edges, clocks


INTEGRATION_BASIS = (
    "trapezoids between same-direction samples in clock-verified steps, "
    "adjacent holds at step edges, previous sample elsewhere"
)


def step_areas(time, values, durations, clocks, current, threshold=0.0):
    """Area per support interval. Keep the head, tail and invalid-clock holds intact.

    The left hold for a logged interval is already in values * durations.
    Only the part between two actual timestamps gets a trapezoid correction.
    """
    areas = values * durations
    if not clocks:
        return areas
    interior = np.zeros(len(time) - 1, dtype=bool)
    for start, end in pairwise([*clocks, len(time)]):
        if clocks[start] is not None:
            interior[start:end - 1] = True
    positive, negative = current > threshold, current < -threshold
    interior &= (positive[:-1] & positive[1:]) | (negative[:-1] & negative[1:])
    valid = np.isfinite(values) & np.isfinite(current)
    interior &= valid[:-1] & valid[1:]
    left = np.flatnonzero(interior)
    areas[left] += 0.5 * (values[left + 1] - values[left]) * (time[left + 1] - time[left])
    return areas

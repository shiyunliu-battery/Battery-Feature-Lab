"""Tester step origins and the time represented by each logged sample."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import polars as pl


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
            continue
        clocks[start] = step_clock_duration(elapsed, t, start, end)
        if clocks[start] is not None:
            previous = t[start - 1] if start else 0.0
            edges[start] = min(t[start], max(previous, t[start] - elapsed[start]))
    return edges, clocks

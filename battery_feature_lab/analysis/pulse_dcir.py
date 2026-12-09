"""Fixed-time DC resistance from an instrument's pulse and rest samples."""

from __future__ import annotations

from typing import Any

import numpy as np

HPPC_REFERENCE = "https://doi.org/10.5281/zenodo.10207731"
DCIR_TIME_S = 0.1
REST_BASELINE_SAMPLES = 11
STEP_CLOCK_TOLERANCE_S = 0.02


def step_clock(
    signal: dict[str, Any], start: int, end: int
) -> tuple[str, np.ndarray, float] | None:
    """Resolve the step start from an instrument clock consistent with elapsed test time."""
    if start == 0:
        return None
    times = signal["t"]
    for name, values in signal.get("step_clocks", {}).items():
        elapsed = values[start:end]
        if (
            elapsed.size < 2
            or not np.all(np.isfinite(elapsed))
            or np.any(np.diff(elapsed) < 0)
            or elapsed[0] < 0
        ):
            continue
        origins = times[start:end] - elapsed
        if not np.all(np.isfinite(origins)) or np.ptp(origins) > STEP_CLOCK_TOLERANCE_S:
            continue
        origin = float(np.median(origins))
        if times[start - 1] - STEP_CLOCK_TOLERANCE_S <= origin <= times[start] + 1e-6:
            return name, elapsed, float(np.clip(origin, times[start - 1], times[start]))
    # A rest and a pulse recorded at the same test timestamp also locate the edge.
    # With a gap between them the first active sample alone does not locate it.
    if times[start] == times[start - 1]:
        elapsed = times[start:end] - times[start]
        if np.all(np.isfinite(elapsed)) and np.all(np.diff(elapsed) >= 0):
            return "shared_test_time_edge", elapsed, float(times[start])
    return None


def pulse_checkpoint(
    signal: dict[str, Any],
    pulse: dict[str, Any],
    *,
    rest_current_threshold_a: float,
    plateau_tolerance: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Interpolate measured voltage and current at 0.1 s within a current step."""
    start, end = pulse["start"], pulse["end"]
    clock = step_clock(signal, start, end)
    if clock is None:
        return None, "pulse_step_clock_unverified"
    clock_name, elapsed, onset = clock

    rest = signal["segments"][pulse["segment"] - 1]
    baseline_start = start - REST_BASELINE_SAMPLES
    if baseline_start < rest["start"]:
        return None, "too_few_rest_samples_for_dcir_baseline"
    baseline = slice(baseline_start, start)
    current, voltage = signal["i"], signal["v"]
    if not np.all(np.isfinite(current[baseline])) or not np.all(np.isfinite(voltage[baseline])):
        return None, "nonfinite_dcir_baseline"
    if np.any(np.abs(current[baseline]) > rest_current_threshold_a):
        return None, "dcir_baseline_not_at_rest"

    exact = np.flatnonzero(np.abs(elapsed - DCIR_TIME_S) <= 1e-9)
    right = int(np.searchsorted(elapsed, DCIR_TIME_S))
    if exact.size:
        if exact.size > 1 and (
            np.ptp(current[start + exact]) != 0 or np.ptp(voltage[start + exact]) != 0
        ):
            return None, "dcir_time_has_conflicting_samples"
        brackets = exact[:1]
    elif 0 < right < elapsed.size:
        brackets = np.array([right - 1, right])
    else:
        return None, "dcir_time_not_bracketed"
    if np.ptp(elapsed[brackets]) > 2 * DCIR_TIME_S + 1e-9:
        return None, "dcir_bracket_wider_than_0_2_s"
    rows = start + brackets
    if not np.all(np.isfinite(current[rows])) or not np.all(np.isfinite(voltage[rows])):
        return None, "nonfinite_dcir_bracket"
    plateau = pulse["current_a"]
    if np.any(np.abs(current[rows] - plateau) > plateau_tolerance * abs(plateau)):
        return None, "dcir_bracket_not_on_current_plateau"

    # Naylor Marlow, Chen & Wu (2024), “Degradation in parallel-connected lithium-ion
    # battery packs under thermal gradients”, Calculate_HPPC_Resistance_Corr.m.
    baseline_v = float(np.mean(voltage[baseline]))
    baseline_a = float(np.mean(current[baseline]))
    voltage_at_target = float(np.interp(DCIR_TIME_S, elapsed[brackets], voltage[rows]))
    current_at_target = float(np.interp(DCIR_TIME_S, elapsed[brackets], current[rows]))
    delta_a = current_at_target - baseline_a
    resistance = (
        (voltage_at_target - baseline_v) / delta_a
        if abs(delta_a) > rest_current_threshold_a
        else None
    )
    if resistance is None or not np.isfinite(resistance) or resistance <= 0:
        return None, "dcir_voltage_and_current_step_invalid"
    return {
        "value_ohm": resistance,
        "target_s": DCIR_TIME_S,
        "clock": clock_name,
        "onset_time_s": onset,
        "sample_times_s": elapsed[brackets].tolist(),
        "sample_test_times_s": signal["t"][rows].tolist(),
        "baseline_samples": REST_BASELINE_SAMPLES,
        "baseline_test_times_s": signal["t"][baseline][[0, -1]].tolist(),
        "baseline_v": baseline_v,
        "baseline_a": baseline_a,
        "voltage_v": voltage_at_target,
        "current_a": current_at_target,
    }, None

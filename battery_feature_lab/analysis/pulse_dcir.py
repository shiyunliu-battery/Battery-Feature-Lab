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


def _edge(
    signal: dict[str, Any], pulse: dict[str, Any], rest_current_threshold_a: float
) -> tuple[dict[str, Any] | None, str | None]:
    """The step clock of a pulse and the rest baseline before it, or why they cannot be used."""
    start = pulse["start"]
    clock = step_clock(signal, start, pulse["end"])
    if clock is None:
        return None, "pulse_step_clock_unverified"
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
    return {
        "start": start, "clock": clock[0], "elapsed": clock[1], "onset_time_s": clock[2], "baseline": baseline,
        "baseline_v": float(np.mean(voltage[baseline])), "baseline_a": float(np.mean(current[baseline])),
    }, None


def _anchor(signal, edge, target_s, rows, voltage_v, current_a, threshold) -> tuple[dict[str, Any] | None, str | None]:
    """Voltage step over current step at ``target_s`` after the step began, against the rest baseline."""
    delta_a = current_a - edge["baseline_a"]
    if abs(delta_a) <= threshold:
        return None, "dcir_voltage_and_current_step_invalid"
    resistance = (voltage_v - edge["baseline_v"]) / delta_a
    if not np.isfinite(resistance) or resistance <= 0:
        return None, "dcir_voltage_and_current_step_invalid"
    return {
        "value_ohm": float(resistance),
        "target_s": float(target_s),
        "clock": edge["clock"],
        "onset_time_s": edge["onset_time_s"],
        "sample_times_s": edge["elapsed"][rows - edge["start"]].tolist(),
        "sample_test_times_s": signal["t"][rows].tolist(),
        "baseline_samples": REST_BASELINE_SAMPLES,
        "baseline_test_times_s": signal["t"][edge["baseline"]][[0, -1]].tolist(),
        "baseline_v": edge["baseline_v"],
        "baseline_a": edge["baseline_a"],
        "voltage_v": float(voltage_v),
        "current_a": float(current_a),
    }, None


def pulse_checkpoint(
    signal: dict[str, Any],
    pulse: dict[str, Any],
    *,
    rest_current_threshold_a: float,
    plateau_tolerance: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """Interpolate measured voltage and current at 0.1 s within a current step."""
    start = pulse["start"]
    edge, why = _edge(signal, pulse, rest_current_threshold_a)
    if edge is None:
        return None, why
    elapsed = edge["elapsed"]
    current, voltage = signal["i"], signal["v"]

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
    voltage_at_target = float(np.interp(DCIR_TIME_S, elapsed[brackets], voltage[rows]))
    current_at_target = float(np.interp(DCIR_TIME_S, elapsed[brackets], current[rows]))
    return _anchor(signal, edge, DCIR_TIME_S, rows, voltage_at_target, current_at_target, rest_current_threshold_a)


def first_valid_anchor(
    signal: dict[str, Any],
    pulse: dict[str, Any],
    *,
    rest_current_threshold_a: float,
    plateau_tolerance: float,
    settle_fraction: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """The voltage step at the first settled sample on the current plateau, for an R0 anchor where no samples
    bracket 0.1 s. Its time after the step began is recorded as ``target_s``. The sample must be past the jump: the
    voltage that follows it moves by at most ``settle_fraction`` of the step so far (some cyclers log the first sample
    of a step with the new current but a voltage part-way). This is not the fixed-time 0.1 s DC resistance."""
    start, end = pulse["start"], pulse["end"]
    edge, why = _edge(signal, pulse, rest_current_threshold_a)
    if edge is None:
        return None, why
    current, voltage = signal["i"], signal["v"]
    plateau = pulse["current_a"]
    for j in range(start, end - 1):
        if not (np.isfinite(current[j]) and np.isfinite(voltage[j]) and np.isfinite(voltage[j + 1])):
            continue
        if abs(current[j] - plateau) > plateau_tolerance * abs(plateau) or edge["elapsed"][j - start] <= 0:
            continue
        step = abs(voltage[j] - edge["baseline_v"])
        if step > 0 and abs(voltage[j + 1] - voltage[j]) <= settle_fraction * step:
            anchor, why = _anchor(signal, edge, edge["elapsed"][j - start], np.array([j]), voltage[j], current[j],
                                  rest_current_threshold_a)
            if anchor is not None:
                anchor["anchor"] = "first_valid_sample"
            return anchor, why
    return None, "no_settled_sample_on_the_current_plateau"

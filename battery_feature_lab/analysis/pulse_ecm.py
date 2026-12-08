"""Step-timed HPPC resistance and the closed-form Thevenin pulse response."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares

HPPC_REFERENCE = "https://doi.org/10.5281/zenodo.10207731"
DCIR_TIME_S = 0.1
REST_BASELINE_SAMPLES = 11
STEP_CLOCK_TOLERANCE_S = 0.02


def _step_clock(
    signal: dict[str, Any], start: int, end: int,
) -> tuple[str, np.ndarray, float] | None:
    """Check that the instrument step clock agrees with elapsed test time."""

    if start == 0:
        return None
    times = signal["t"]
    for name, values in signal.get("step_clocks", {}).items():
        elapsed = values[start:end]
        if (
            elapsed.size < 2 or not np.all(np.isfinite(elapsed))
            or np.any(np.diff(elapsed) < 0) or elapsed[0] < 0
        ):
            continue
        origins = times[start:end] - elapsed
        origin = float(np.median(origins))
        if np.ptp(origins) > STEP_CLOCK_TOLERANCE_S:
            continue
        # Allow sub-microsecond rounding of a recorded sample at the edge.
        if times[start - 1] - STEP_CLOCK_TOLERANCE_S <= origin <= times[start] + 1e-6:
            return name, elapsed, float(np.clip(origin, times[start - 1], times[start]))
    return None


def pulse_checkpoint(
    signal: dict[str, Any],
    pulse: dict[str, Any],
    *,
    rest_current_threshold_a: float,
) -> tuple[dict[str, Any] | None, str | None]:
    """The Marlow et al. two-point interpolation, on one measured current plateau."""

    start, end = pulse["start"], pulse["end"]
    clock = _step_clock(signal, start, end)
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

    right = int(np.searchsorted(elapsed, DCIR_TIME_S))
    if right < elapsed.size and abs(elapsed[right] - DCIR_TIME_S) <= 1e-9:
        brackets = np.array([right])
    elif right > 0 and abs(elapsed[right - 1] - DCIR_TIME_S) <= 1e-9:
        brackets = np.array([right - 1])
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
    if np.any(np.abs(current[rows] - plateau) > 0.05 * abs(plateau)):
        return None, "dcir_bracket_not_on_current_plateau"

    baseline_v = float(np.mean(voltage[baseline]))
    baseline_a = float(np.mean(current[baseline]))
    v_at = float(np.interp(DCIR_TIME_S, elapsed[brackets], voltage[rows]))
    i_at = float(np.interp(DCIR_TIME_S, elapsed[brackets], current[rows]))
    delta_a = i_at - baseline_a
    resistance = (v_at - baseline_v) / delta_a if abs(delta_a) > rest_current_threshold_a else None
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
        "voltage_v": v_at,
        "current_a": i_at,
    }, None


def rectangular_window(
    signal: dict[str, Any], pulse: dict[str, Any], window: dict[str, Any],
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve the pulse edges and the baseline used by the analytical waveform."""

    start, end = pulse["start"], pulse["end"]
    after = signal["segments"][pulse["segment"] + 1]
    times = signal["t"]
    on = _step_clock(signal, start, end)
    off = _step_clock(signal, end, after["end"])
    time_on = on[2] if on is not None else float(times[start])
    time_off = off[2] if off is not None else float(times[end])
    pulse_intervals = np.diff(times[start:end])
    pulse_intervals = pulse_intervals[pulse_intervals > 0]
    return {
        **window,
        "pulse_elapsed_s": window["t"] + window["t_origin"] - time_on,
        "pulse_duration_s": time_off - time_on,
        "pulse_active": np.abs(window["i"] - pulse["current_a"]) <= 0.05 * abs(pulse["current_a"]),
        "pulse_current_a": pulse["current_a"],
        "pulse_reference_v": float(window["v"][0]) if checkpoint is None else checkpoint["baseline_v"],
        "sample_interval_s": (
            float(np.median(pulse_intervals)) if pulse_intervals.size else window["sample_interval_s"]
        ),
        "pulse_clock": on[0] if on is not None else "first_current_sample",
        "rest_clock": off[0] if off is not None else "first_rest_sample",
        "checkpoint": checkpoint,
    }


def fit_pulse_once(
    window: dict[str, Any],
    n_rc: int,
    start: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    capacity_ah: float,
    slope_v_per_soc: float,
    _temperature_c: float,
) -> dict[str, float]:
    """Fit a relaxed cell's pulse and recovery, with an exact finite-time anchor when observed."""

    elapsed = window["pulse_elapsed_s"]
    duration = window["pulse_duration_s"]
    if duration <= 0:
        raise ValueError("pulse duration is not positive")
    active = window["pulse_active"]
    active_elapsed = np.clip(elapsed, 0.0, duration)
    recovery_elapsed = np.maximum(elapsed - duration, 0.0)
    checkpoint = window["checkpoint"]
    current = window["pulse_current_a"] - (checkpoint["baseline_a"] if checkpoint else 0.0)
    ocv_rate = slope_v_per_soc / (3600.0 * capacity_ah)
    measured_v = (
        window["v"] - window["pulse_reference_v"] - current * ocv_rate * active_elapsed
    )
    anchor = checkpoint["value_ohm"] - ocv_rate * DCIR_TIME_S if checkpoint else None

    branch_numbers = range(1, n_rc + 1)
    r_bounds = bounds["R0 [Ohm]"]
    dt = window["sample_interval_s"]
    tau_bounds = (max(2.0 * dt, 1e-3), 5.0 * float(elapsed[-1]))
    initial = [start[f"R{k} [Ohm]"] for k in branch_numbers]
    initial += [start[f"R{k} [Ohm]"] * start[f"C{k} [F]"] for k in branch_numbers]
    limits = [r_bounds] * n_rc + [tau_bounds] * n_rc
    if anchor is None:
        initial.append(start["R0 [Ohm]"])
        limits.append(r_bounds)
    lower, upper = np.log(np.asarray(limits)).T

    def predict(log_params: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        params = np.exp(log_params)
        rs, taus = params[:n_rc], params[n_rc:2 * n_rc]
        exponentials = -np.expm1(-active_elapsed[:, None] / taus)
        exponentials *= np.exp(-recovery_elapsed[:, None] / taus)
        r0 = float(params[-1] if anchor is None else anchor + np.expm1(-DCIR_TIME_S / taus) @ rs)
        predicted = current * (active * r0 + exponentials @ rs)
        return r0, rs, taus, predicted

    def residual(log_params: np.ndarray) -> np.ndarray:
        r0, _, _, predicted = predict(log_params)
        r0_violation = r0 - np.clip(r0, *r_bounds)
        return np.r_[predicted - measured_v, abs(current) * np.sqrt(elapsed.size) * r0_violation]

    result = least_squares(residual, np.clip(np.log(initial), lower, upper), bounds=(lower, upper))
    r0, rs, taus, predicted = predict(result.x)
    if not result.success or not np.isfinite(r0) or r0 <= 0:
        raise ValueError("no positive series resistance satisfies the pulse fit")
    out = {"R0 [Ohm]": r0, "rmse_v": float(np.sqrt(np.mean((predicted - measured_v) ** 2)))}
    for k, r, tau in zip(branch_numbers, rs, taus, strict=True):
        out[f"R{k} [Ohm]"] = float(r)
        out[f"C{k} [F]"] = float(tau / r)
    return out

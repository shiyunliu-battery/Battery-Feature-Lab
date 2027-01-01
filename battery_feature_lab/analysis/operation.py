"""Operation phase, mode, and exposure analysis."""

from __future__ import annotations

from decimal import Decimal
from itertools import pairwise
from statistics import median
from typing import Any

import numpy as np
import polars as pl
import pyprobe

from battery_feature_lab._version import PROVIDER_VERSION
from battery_feature_lab.analysis.adapters import pyprobe_experiment, temperature_column
from battery_feature_lab.analysis.numerics import (
    integrate_previous,
    integrate_trapezoid,
    json_number,
    previous_intervals,
    reported_delta,
    weighted_quantile,
    weighted_summary,
)
from battery_feature_lab.analysis.schema import (
    ANALYSIS_POLICY_VERSION,
    DEFAULT_ANALYSIS_POLICY,
    AnalysisConfig,
    cycle_key,
    make_record,
    metric,
)
from battery_feature_lab.identification import (
    IdentificationSettings,
    current_phases,
    current_scale,
    current_shape,
    derived_rest_threshold,
    source_phases,
)
from battery_feature_lab.timing import (
    INTEGRATION_BASIS,
    recorded_difference,
    recorded_median,
    step_areas,
    step_support,
)

PYPROBE_REFERENCE = "https://doi.org/10.21105/joss.07474"

# Column each PyProBE candidate filter compares against its modal value.
PYPROBE_MODE_COLUMNS = {"constant_current": "Current [A]", "constant_voltage": "Voltage [V]"}
PYPROBE_MODE_UNDEFINED = (
    "pyprobe_modal_reference_undefined:all_values_distinct_at_4_significant_figures"
)


def _pyprobe_modal_reference_defined(frame: pl.DataFrame, column: str) -> bool:
    """Whether PyProBE's constant-current/voltage filter has a single reference value.

    PyProBE 2.6 keeps rows within 0.1 % of ``abs(column).round_sig_figs(4).mode()``.
    Polars returns every tied modal value, in hash order. When all rounded values in the
    window are distinct, the mode has one value per row, the comparison runs row by row
    against that reordered list, and the candidate count changes between identical runs.
    Other ties make Polars raise a shape error, which BFL already records as a provider
    error. This check mirrors PyProBE's expression and reports only the silent case.
    """

    if frame.height <= 1:
        return True
    modal = frame.select(pl.col(column).abs().round_sig_figs(4).mode())
    return modal.height != frame.height


def analyze_operation(
    frame: pl.DataFrame,
    pyprobe_frame: pl.DataFrame | None,
    *,
    config: AnalysisConfig,
    cell_id: str,
    cycle_id: int | None,
    provider_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build representative-cycle operation records and return segment metadata."""

    selected = _select_cycle(frame, cycle_id)
    selected_pyprobe = _select_pyprobe_cycle(pyprobe_frame, cycle_id)
    mode_policy = _mode_policy_values(config)
    phases = _phase_segments(
        selected,
        config.rest_current_threshold_a,
        minimum_sample_count=int(mode_policy["minimum_sample_count"]),
        outlier_factor=config.sampling_interval_outlier_factor,
    )
    _add_adjacency(phases)
    records: list[dict[str, Any]] = []

    analysis_scope = _frame_source_interval(selected)
    phase_filter_counts = _pyprobe_phase_counts(
        selected_pyprobe, provider_calls, source_interval=analysis_scope
    )
    for segment in phases:
        flags = list(segment["flags"])
        observation_columns = _observation_columns(selected, segment["phase"])
        observations = _segment_observations(selected, segment, observation_columns, config)
        timing = segment["timing"]
        if any(key.endswith("_since_previous") for key in observations):
            index = "record_index" if "record_index" in selected.columns else "_source_row"
            previous = segment["start"] - 1
            timing["counter_baseline_record"] = int(selected[index][previous])
            gap = segment["source_interval"]["support_start_time_s"] - selected["test_time_s"][previous]
            timing["counter_handover_s"] = float(gap)
            # A previous hold of zero contributes no charge or energy to the comparison.
            timing["counter_baseline_aligned"] = gap == 0 or selected["current_a"][previous] == 0
        if segment["phase"] in {"charge", "discharge"}:
            _check_counter(observations, timing, flags, config)
        phase_filter_count = phase_filter_counts.get(segment["phase"])
        if segment["phase"] in {"charge", "discharge", "rest"} and phase_filter_count is None:
            flags.append("pyprobe_phase_filter_unavailable_for_qa")
        records.append(
            make_record(
                record_id=f"operation.phase_segment:{cycle_key(cycle_id)}:{segment['segment_index']}",
                record_type="operation.phase_segment",
                cell_id=cell_id,
                cycle_scope=cycle_id,
                source_intervals=[segment["source_interval"]],
                attributes={
                    "phase": segment["phase"],
                    "previous_phase": segment.get("previous_phase"),
                    "next_phase": segment.get("next_phase"),
                    "source_step_index": segment.get("source_step_index"),
                    **segment["tester"],
                    "segmentation_basis": segment["segmentation_basis"],
                    "phase_label_basis": segment["phase_label_basis"],
                    "pyprobe_window_phase_filter_rows": phase_filter_count,
                    "pyprobe_phase_filter_role": "independent_window_level_QA_only",
                    "observation_columns": observation_columns,
                    "timing": segment["timing"],
                },
                metrics={
                    "duration": metric(segment["duration_s"], "s"),
                    "sample_count": metric(segment["sample_count"], "1"),
                    **observations,
                },
                provider="BFL",
                method_name="source_step_and_current_phase_segmentation_v2",
                provider_version=PROVIDER_VERSION,
                parameters={
                    "rest_current_threshold_a": config.rest_current_threshold_a,
                    "observation_method": (
                        "first_last_finite_samples_and_finite_sample_statistics;"
                        " zoh_first_sample_over_unlogged_head_then_previous_sample_to_support_end;"
                        " trapezoid_capacity_and_energy_between_first_and_last_sample;"
                        " step_clock_trapezoid_adds_first_sample_over_head;"
                        " supported_trapezoid_also_adds_last_sample_over_tail;"
                        " since_previous_uses_preceding_record_of_same_cycle_and_directional_counter;"
                        " compare_clock_to_previous_only_at_origin_or_zero_hold_else_use_logged_counter_span;"
                        " reported_accumulators_first_last_finite_sample_in_segment;"
                        " reported_change_requires_non_decreasing_values;"
                        " reconciliation_trapezoid_between_first_and_last_reported_samples_minus_reported_change"
                    ),
                    "reported_monotonic_tolerance": _REPORTED_MONOTONIC_TOLERANCE,
                    "sampling_interval_outlier_factor": config.sampling_interval_outlier_factor,
                },
                references=[
                    "https://github.com/shiyunliu-battery/Battery-Data-Steward/blob/main/docs/step-cycle-semantics.md",
                    "https://github.com/battery-data-alliance/battery-data-format",
                    PYPROBE_REFERENCE,
                ],
                quality_status="warning" if flags else "ok",
                quality_flags=flags,
                interpretation_limits=[
                    "Phase labels describe electrical direction, not a named test protocol."
                ],
            )
        )

    for segment in phases:
        mode, mode_attributes, mode_flags = _mode_for_segment(
            selected,
            selected_pyprobe,
            segment,
            phases,
            provider_calls,
            mode_policy,
        )
        segment["mode"] = mode
        records.append(
            make_record(
                record_id=f"operation.mode_segment:{cycle_key(cycle_id)}:{segment['segment_index']}",
                record_type="operation.mode_segment",
                cell_id=cell_id,
                cycle_scope=cycle_id,
                source_intervals=[segment["source_interval"]],
                attributes={
                    "mode": mode,
                    "phase": segment["phase"],
                    "source_step_index": segment.get("source_step_index"),
                    "segmentation_basis": segment["segmentation_basis"],
                    **mode_attributes,
                },
                metrics={
                    "duration": metric(segment["duration_s"], "s"),
                    "sample_count": metric(segment["sample_count"], "1"),
                },
                provider="PyProBE+BFL" if selected_pyprobe is not None else "BFL",
                method_name=(
                    "pyprobe_candidates_with_conservative_mode_gate"
                    if selected_pyprobe is not None
                    else "current_shape_mode_gate_v1"
                ),
                provider_version=(
                    f"PyProBE {pyprobe.__version__}; {PROVIDER_VERSION}"
                    if selected_pyprobe is not None
                    else PROVIDER_VERSION
                ),
                parameters=mode_policy,
                references=[PYPROBE_REFERENCE],
                applicability_status="unmatched" if mode == "unmatched" else "matched",
                applicability_reasons=mode_flags,
                quality_status="warning" if mode_flags else "ok",
                quality_flags=mode_flags,
                interpretation_limits=[
                    "The closed vocabulary describes waveform shape only.",
                    "A named protocol is emitted only when supplied as declared metadata.",
                ],
            )
        )

    mode_records = [
        record for record in records if record["record_type"] == "operation.mode_segment"
    ]
    records.append(
        _window_summary_record(
            selected,
            phases,
            mode_records,
            config,
            cell_id,
            cycle_id,
            pyprobe_available=selected_pyprobe is not None,
            mode_policy=mode_policy,
        )
    )
    records.append(_exposure_record(selected, config, cell_id, cycle_id))
    return records, phases


# Source accumulators, most specific first: a directional column for the segment's phase, then
# the undirected column the source wrote (kept by BDS as source_* or raw:source_*).
_REPORTED_COLUMNS = {
    "capacity": {
        "charge": ("charge_capacity_ah",),
        "discharge": ("discharge_capacity_ah",),
        "any": ("source_capacity_ah", "raw:source_capacity_ah"),
    },
    "energy": {
        "charge": ("charge_energy_wh",),
        "discharge": ("discharge_energy_wh",),
        "any": ("source_energy_wh", "raw:source_energy_wh"),
    },
}
_REPORTED_MONOTONIC_TOLERANCE = 1e-10


def _observation_columns(frame: pl.DataFrame, phase: str) -> dict[str, str | None]:
    """Columns one segment's observations read; absent channels stay absent."""

    def first(*names: str) -> str | None:
        return next((name for name in names if name in frame.columns), None)

    def reported(kind: str) -> str | None:
        candidates = _REPORTED_COLUMNS[kind]
        return first(*candidates.get(phase, ()), *candidates["any"])

    analysis_temperature = temperature_column(frame)
    ambient = first("ambient_temperature_deg_c")
    return {
        "voltage": first("voltage_v"),
        "current": first("current_a"),
        "temperature": analysis_temperature,
        "ambient_temperature": ambient if ambient != analysis_temperature else None,
        "reported_capacity": reported("capacity"),
        "reported_energy": reported("energy"),
    }


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _segment_observations(
    frame: pl.DataFrame,
    segment: dict[str, Any],
    columns: dict[str, str | None],
    config: AnalysisConfig,
) -> dict[str, dict[str, Any]]:
    """Terminal values, statistics and integral estimates of one phase segment.

    The step clock bounds the head plus logged samples. The support estimate also
    includes the handover to the next step. Both hold the nearest endpoint at edges.
    A missing channel gives ``not_computable`` metrics, never an estimate.
    """

    sub = frame.slice(segment["start"], segment["end"] - segment["start"])
    time = sub["test_time_s"].cast(pl.Float64, strict=False).to_numpy()
    support_end = segment["source_interval"].get("end_time_s")
    support_time = np.r_[time, support_end]
    support_time[0] = segment["source_interval"]["support_start_time_s"]

    def series(name: str | None) -> np.ndarray | None:
        if name is None:
            return None
        return sub[name].cast(pl.Float64, strict=False).to_numpy()

    def terminal_and_range(values: np.ndarray | None, unit: str, quantity: str) -> dict[str, dict[str, Any]]:
        finite = _finite(values) if values is not None else np.asarray([], dtype=float)
        reason = None if finite.size else ("channel_absent" if values is None else "no_finite_samples")

        def value(function: Any) -> Any:
            return json_number(function(finite)) if finite.size else None

        return {
            f"start_{quantity}": metric(value(lambda x: x[0]), unit, reason=reason),
            f"end_{quantity}": metric(value(lambda x: x[-1]), unit, reason=reason),
            f"{quantity}_min": metric(value(np.min), unit, reason=reason),
            f"{quantity}_max": metric(value(np.max), unit, reason=reason),
        }

    voltage = series(columns["voltage"])
    current = series(columns["current"])
    out: dict[str, dict[str, Any]] = {}
    out.update(terminal_and_range(voltage, "V", "voltage"))
    absolute = np.abs(current) if current is not None else None
    finite_current = _finite(absolute) if absolute is not None else np.asarray([], dtype=float)
    reason = None if finite_current.size else ("channel_absent" if current is None else "no_finite_samples")
    for name, function in (("median", recorded_median), ("min", np.min), ("max", np.max)):
        out[f"absolute_current_{name}"] = metric(
            json_number(function(finite_current)) if finite_current.size else None, "A", reason=reason
        )
    power = absolute * np.abs(voltage) if absolute is not None and voltage is not None else None
    for kind, values, unit in (("capacity", absolute, "Ah"), ("energy", power, "Wh")):
        if values is None:
            out[f"zoh_{kind}"] = metric(None, unit, reason="channel_absent")
            out[f"trapezoid_{kind}"] = metric(None, unit, reason="channel_absent")
        else:
            total, _ = integrate_previous(
                support_time, np.r_[values, np.nan], scale=1.0 / 3600.0,
                sampling_interval_outlier_factor=config.sampling_interval_outlier_factor,
            )
            out[f"zoh_{kind}"] = metric(json_number(total) if total is not None else None, unit,
                                        reason=None if total is not None else "no_valid_interval")
            # The tester only timestamps through its final reading. Keep any
            # remaining handover gap out of this separate, clock-bounded estimate.
            if segment["timing"]["step_clock_elapsed_s"] is not None:
                bounded, _ = integrate_previous(np.r_[support_time[:-1], time[-1]], np.r_[values, np.nan],
                                                scale=1.0 / 3600.0)
                out[f"step_clock_zoh_{kind}"] = metric(bounded, unit, reason="no_valid_interval" if bounded is None else None)
            trapezoid = integrate_trapezoid(time, values, scale=1.0 / 3600.0)
            out[f"trapezoid_{kind}"] = metric(
                json_number(trapezoid) if trapezoid is not None else None, unit,
                reason=None if trapezoid is not None else "no_valid_interval",
            )
            timing = segment["timing"]
            # Any phase that opens a step at a validated origin has a known head, also when the step goes on
            # after it (a discharge that ends in a short charge or rest inside the same step).
            if timing.get("origin_clock_verified") and np.all(np.isfinite(values)):
                bounded = (trapezoid or 0.0) + values[0] * timing["head_s"] / 3600
                if time[-1] > support_time[0]:
                    out[f"step_clock_trapezoid_{kind}"] = metric(float(bounded), unit)
                if timing["step_clock_elapsed_s"] is not None and support_end > support_time[0]:
                    supported = bounded + values[-1] * timing["tail_s"] / 3600
                    out[f"supported_trapezoid_{kind}"] = metric(float(supported), unit)
        counter = columns[f"reported_{kind}"]
        reported = series(counter)
        out.update(_reported_observations(kind, unit, time, reported, values))
        # A directional counter can also span the handover. Keep this distinct
        # from the within-segment difference, including its actual baseline.
        start = segment["start"]
        if (start and counter in _REPORTED_COLUMNS[kind].get(segment["phase"], ())
                and segment["timing"].get("origin_clock_verified")
                and ("cycle_index" not in frame.columns or frame["cycle_index"][start] == frame["cycle_index"][start - 1])):
            previous = frame[counter].slice(start - 1, 1).cast(pl.Float64, strict=False)[0]
            if previous is not None and np.isfinite(previous) and np.all(np.isfinite(reported)):
                delta, _ = reported_delta(np.r_[previous, reported])
                if delta is not None:
                    out[f"reported_{kind}_since_previous"] = metric(delta, unit)
    for quantity, column in (("temperature", columns["temperature"]),
                             ("ambient_temperature", columns["ambient_temperature"])):
        values = series(column)
        out.update(terminal_and_range(values, "degC", quantity))
        finite = _finite(values) if values is not None else np.asarray([], dtype=float)
        out[f"{quantity}_mean"] = metric(
            json_number(np.mean(finite)) if finite.size else None, "degC",
            reason=None if finite.size else ("channel_absent" if values is None else "no_finite_samples"),
        )
    return out


def _reported_observations(
    kind: str,
    unit: str,
    time: np.ndarray,
    reported: np.ndarray | None,
    integrand: np.ndarray | None,
) -> dict[str, dict[str, Any]]:
    """The source accumulator at the segment's first and last finite samples, and a reconciliation.

    ``reported_<kind>_change`` is the last minus the first finite value, computed only when the
    values do not decrease inside the segment (no reset or rollover inside it), so it does not
    depend on where the source resets its accumulator. ``trapezoid_<kind>_minus_reported_change``
    integrates the logged samples between the same two samples with the trapezoid rule and
    subtracts the reported change; it is positive when the integral exceeds the source's value.
    The trapezoid is used because the source integrates far more often than it logs, so the
    difference reflects the accumulator rather than the logging interval (previous-sample ZOH
    over a falling discharge voltage logged every 16 s exceeds the source's energy by about 0.1 %).
    """

    absent = "channel_absent" if reported is None else "no_finite_samples"
    names = (f"reported_{kind}_start", f"reported_{kind}_end", f"reported_{kind}_change",
             f"trapezoid_{kind}_minus_reported_change")
    if reported is None or not np.any(np.isfinite(reported)):
        return {name: metric(None, unit, reason=absent) for name in names}
    finite_rows = np.flatnonzero(np.isfinite(reported))
    first_row, last_row = int(finite_rows[0]), int(finite_rows[-1])
    out = {
        names[0]: metric(json_number(reported[first_row]), unit),
        names[1]: metric(json_number(reported[last_row]), unit),
    }
    change, flags = reported_delta(reported, monotonic_tolerance=_REPORTED_MONOTONIC_TOLERANCE)
    if change is None:
        reason = flags[0] if flags else "reported_change_not_computable"
        out[names[2]] = metric(None, unit, reason=reason)
        out[names[3]] = metric(None, unit, reason=reason)
        return out
    out[names[2]] = metric(json_number(change), unit)
    if integrand is None:
        out[names[3]] = metric(None, unit, reason="channel_absent")
        return out
    integral = integrate_trapezoid(
        time[first_row:last_row + 1], integrand[first_row:last_row + 1], scale=1.0 / 3600.0
    )
    out[names[3]] = (
        metric(json_number(integral - change), unit)
        if integral is not None
        else metric(None, unit, reason="no_valid_interval")
    )
    return out


def _select_cycle(frame: pl.DataFrame, cycle_id: int | None) -> pl.DataFrame:
    if cycle_id is None or "cycle_index" not in frame.columns:
        return frame.sort("test_time_s", maintain_order=True)
    return frame.filter(pl.col("cycle_index") == cycle_id).sort("test_time_s", maintain_order=True)


def _select_pyprobe_cycle(frame: pl.DataFrame | None, cycle_id: int | None) -> pl.DataFrame | None:
    if frame is None or cycle_id is None:
        return frame
    return frame.filter(pl.col("Cycle") == cycle_id)


def _mode_policy_values(config: AnalysisConfig) -> dict[str, Any]:
    """Resolve the exact validated thresholds used by operation mode gates."""

    return {
        "analysis_policy_version": ANALYSIS_POLICY_VERSION,
        "rest_current_threshold_a": config.rest_current_threshold_a,
        "cc_current_cv_limit": config.policy("mode_cc_current_cv_max"),
        "cv_voltage_range_limit_v": config.policy("mode_cv_voltage_range_max_v"),
        "cv_voltage_slope_limit_v_per_s": config.policy("mode_cv_voltage_slope_max_v_per_s"),
        "cv_taper_ratio_limit": config.policy("mode_cv_taper_ratio_max"),
        "cv_nonincreasing_fraction_min": config.policy("mode_cv_nonincreasing_fraction_min"),
        "minimum_sample_count": int(config.policy("mode_min_samples")),
        "cv_taper_noise_tolerance": (
            "max(cv_taper_noise_absolute_floor_a, cv_taper_noise_relative_factor * segment max |I|)"
        ),
        "cv_taper_noise_absolute_floor_a": config.policy("mode_taper_absolute_noise_a"),
        "cv_taper_noise_relative_factor": config.policy("mode_taper_relative_noise_fraction"),
        "dominant_classified_fraction_min": config.policy("mode_dominant_classified_fraction_min"),
    }


def _sample_spacing(times: np.ndarray) -> dict:
    """Describe consecutive recorded times, excluding any estimated head and tail."""
    if len(times) < 2 or not np.all(np.isfinite(times)):
        return {}
    stamps = (Decimal(str(float(t))) for t in times)
    deltas = [b - a for a, b in pairwise(stamps)]
    positive = [dt for dt in deltas if dt > 0]
    summary = {"sample_ties": deltas.count(0), "last_interval_s": float(deltas[-1])}
    if positive:
        summary.update(
            min_interval_s=float(min(positive)),
            median_interval_s=float(median(positive)),
            max_interval_s=float(max(positive)),
        )
    return summary


def _phase_segments(
    frame: pl.DataFrame,
    threshold: float,
    *,
    minimum_sample_count: int | None = None,
    outlier_factor: float = 5.0,
) -> list[dict[str, Any]]:
    if frame.is_empty():
        return []
    effective_minimum = (
        minimum_sample_count
        if minimum_sample_count is not None
        else int(DEFAULT_ANALYSIS_POLICY["mode_min_samples"])
    )
    current = frame["current_a"].cast(pl.Float64).to_numpy()
    inferred = np.full(len(current), "unknown", dtype=object)
    finite_current = np.isfinite(current)
    inferred[finite_current & (np.abs(current) <= threshold)] = "rest"
    inferred[finite_current & (current > threshold)] = "charge"
    inferred[finite_current & (current < -threshold)] = "discharge"
    source_phase = source_phases(frame)
    phases = source_phase if source_phase is not None else inferred
    phase_label_basis = "source_step_type" if source_phase is not None else "current_threshold"
    times = frame["test_time_s"].cast(pl.Float64).to_numpy()
    rows = frame["_source_row"].to_numpy()
    records = frame["record_index"].to_numpy() if "record_index" in frame.columns else rows
    if "step_index" in frame.columns:
        source_steps = (
            frame["step_index"]
            .cast(pl.Int64, strict=False)
            .fill_null(strategy="forward")
            .fill_null(-1)
            .to_numpy()
        )
        step_change = source_steps[1:] != source_steps[:-1]
        segmentation_basis = "source_step_or_phase_change"
    else:
        source_steps = None
        step_change = np.zeros(max(len(phases) - 1, 0), dtype=bool)
        segmentation_basis = "phase_change"
    edges, clocks = step_support(frame)
    tester = {
        attribute: frame[column]
        for attribute, column in (("source_loop_index", "loop_index"), ("source_step_end", "step_end"))
        if column in frame.columns
    }
    cycle_change = np.zeros_like(step_change)
    if source_steps is not None and "cycle_index" in frame.columns:
        cycle = frame["cycle_index"].cast(pl.Float64, strict=False).to_numpy()
        cycle_change = np.isfinite(cycle[1:]) & np.isfinite(cycle[:-1]) & (cycle[1:] != cycle[:-1])
        cycle_change &= (source_steps[1:] >= 0) & (source_steps[:-1] >= 0)
    if source_steps is not None:
        # A drive cycle is one tester step: keep it whole instead of cutting it at every change of direction.
        phases = _dynamic_steps(phases, current, source_steps, step_change | cycle_change, threshold)
    elif source_phase is None:
        phases, step_change = _unnumbered_phases(phases, current, times, threshold)
    phase_change = phases[1:] != phases[:-1]
    boundary_change = phase_change | step_change
    if np.any(cycle_change & ~boundary_change):
        segmentation_basis = "source_cycle_step_or_phase_change"
    boundary_change |= cycle_change
    boundaries = np.r_[0, np.flatnonzero(boundary_change) + 1, len(phases)]
    output: list[dict[str, Any]] = []
    for index, (start, end) in enumerate(pairwise(boundaries)):
        end_time = float(edges[end])
        # Differences of recorded times keep their written precision (no binary noise).
        duration = max(recorded_difference(end_time, edges[start]), 0.0)
        head = recorded_difference(times[start], edges[start])
        tail = recorded_difference(end_time, times[end - 1])
        flags: list[str] = []
        if head > 0:
            flags.append("estimated_step_head")
        if tail > 0 and clocks.get(end) is not None:
            flags.append("estimated_step_tail")
        if (start in clocks and clocks[start] is None) or (end in clocks and clocks[end] is None):
            flags.append("inconsistent_step_clock")
        if tail > 0 and clocks.get(end) is None:
            spacing = np.diff(times[start:end])
            positive = spacing[spacing > 0]
            if not positive.size or tail > outlier_factor * np.median(positive):
                flags.append("unverified_boundary_hold")
        if end - start < effective_minimum:
            flags.append(
                "fewer_than_three_samples"
                if effective_minimum == int(DEFAULT_ANALYSIS_POLICY["mode_min_samples"])
                else "fewer_than_mode_minimum_samples"
            )
        if phases[start] == "unknown":
            flags.append("non_finite_current_phase")
        output.append(
            {
                "segment_index": index,
                "start": int(start),
                "end": int(end),
                "phase": str(phases[start]),
                "source_step_index": (
                    int(source_steps[start]) if source_steps is not None else None
                ),
                # What the tester wrote on the segment's last record: its loop, and why the step ended.
                "tester": {name: column[int(end) - 1] for name, column in tester.items()},
                "segmentation_basis": segmentation_basis,
                "phase_label_basis": (
                    phase_label_basis if phases[start] != "dynamic"
                    else "numbered_step_current_shape" if source_steps is not None else "current_shape"
                ),
                "duration_s": duration,
                "timing": {
                    "observed_sample_span_s": recorded_difference(times[end - 1], times[start]),
                    "sampling": _sample_spacing(times[start:end]),
                    "step_clock_elapsed_s": clocks.get(start) if end in clocks or end == len(times) else None,
                    "origin_clock_verified": clocks.get(start) is not None,
                    "head_s": head,
                    "tail_s": tail,
                    "end_basis": "file_end" if end == len(times) else
                        ("step_clock" if clocks.get(end) is not None else "next_sample"),
                },
                "sample_count": int(end - start),
                "flags": flags,
                "source_interval": {
                    "start_row": int(rows[start]),
                    "end_row": int(rows[end - 1]),
                    "start_record": int(records[start]),
                    "end_record": int(records[end - 1]),
                    "start_time_s": float(times[start]),
                    "support_start_time_s": float(edges[start]),
                    "end_time_s": end_time,
                    "end_sample_time_s": float(times[end - 1]),
                    "end_time_semantics": "exclusive_previous_zoh_support_boundary",
                },
            }
        )
    return output


def _check_counter(observations: dict, timing: dict, flags: list[str], config: AnalysisConfig) -> None:
    """Compare like spans. The logged reconciliation already accounts for missing counter endpoints."""
    def value(name: str) -> float | None:
        return observations.get(name, {}).get("value")

    counter = value("reported_capacity_since_previous")
    integral = value("step_clock_trapezoid_capacity")
    if timing.get("counter_baseline_aligned") and timing["head_s"] > 0 and counter is not None and integral is not None:
        delta = integral - counter
        timing["counter_span"] = "since_previous"
    else:
        delta = value("trapezoid_capacity_minus_reported_change")
        counter = value("reported_capacity_change")
        if delta is not None:
            timing["counter_span"] = "logged"
    floor = config.policy("counter_agreement_floor_ah")
    if delta is None or counter is None:
        result = metric(None, "1", reason="no_tester_counter_over_the_same_span")
    else:
        result = (metric(delta / counter, "1") if counter > floor
                  else metric(None, "1", reason="tester_counter_change_below_floor"))
        if abs(delta) > max(floor, config.policy("capacity_agreement_fraction") * counter):
            flags.append("integral_differs_from_tester_counter")
    observations["integral_minus_counter_fraction"] = result


def _unnumbered_phases(
    phases: np.ndarray, current: np.ndarray, times: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Without step numbers, cut as identify() does: one dynamic block is one phase, and a ramp sample belongs to
    the run beside it. Returns the phases and the cuts between two dynamic blocks.

    Below identify()'s own derived threshold only the dynamic blocks are taken from it, so that noise around zero
    in a rest cannot make one and the given threshold still separates rest from current.
    """
    out = phases.copy()
    cuts = np.zeros(max(len(phases) - 1, 0), dtype=bool)
    derived = derived_rest_threshold(current_scale(current), IdentificationSettings())
    # a threshold passed on from identify() may have been rounded
    same = threshold >= derived or np.isclose(threshold, derived, rtol=1e-4)
    for start, end, phase in current_phases(current, times, max(threshold, derived)):
        if phase == "dynamic" or same:
            out[start:end] = phase
        if phase == "dynamic" and start:
            cuts[start - 1] = True
    return out, cuts


def _dynamic_steps(
    phases: np.ndarray,
    current: np.ndarray,
    steps: np.ndarray,
    change: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Label each numbered step run that identify() calls dynamic as one ``dynamic`` phase.

    The run is the tester's step within one cycle. The rule is
    identify()'s, at the larger of the analysis threshold and identify()'s own derived
    threshold, so that noise around zero in a rest cannot make it dynamic.
    """
    out = phases.copy()
    settings = IdentificationSettings()
    limit = max(threshold, derived_rest_threshold(current_scale(current), settings))
    for start, end in pairwise(np.r_[0, np.flatnonzero(change) + 1, len(phases)]):
        if steps[start] < 0 or end - start <= min(settings.dynamic_sign_changes, settings.dynamic_steps):
            continue
        values = current[start:end]
        values = values[np.isfinite(values)]
        if values.size and current_shape(values, limit, settings)[0] == "dynamic":
            out[start:end] = "dynamic"
    return out


def _add_adjacency(segments: list[dict[str, Any]]) -> None:
    for index, segment in enumerate(segments):
        segment["previous_phase"] = segments[index - 1]["phase"] if index else None
        segment["next_phase"] = segments[index + 1]["phase"] if index + 1 < len(segments) else None


def _pyprobe_phase_counts(
    frame: pl.DataFrame | None,
    calls: list[dict[str, Any]],
    *,
    source_interval: dict[str, Any],
) -> dict[str, int | None]:
    output: dict[str, int | None] = {"charge": None, "discharge": None, "rest": None}
    if frame is None:
        for phase in output:
            calls.append(
                {
                    "provider": "PyProBE",
                    "method": phase,
                    "status": "not_invoked",
                    "reason": "missing_required_channel:voltage_v",
                    "source_interval": source_interval,
                    "role": "window_level_phase_filter_QA",
                }
            )
        return output
    if frame.is_empty():
        return output
    experiment = pyprobe_experiment(frame)
    for phase, _current_count in output.items():  # noqa: PERF102 - mutation during iteration
        try:
            result = getattr(experiment, phase)()
            output[phase] = int(result.data.height)
            calls.append(
                {
                    "provider": "PyProBE",
                    "method": phase,
                    "status": "ok",
                    "rows": output[phase],
                    "source_interval": source_interval,
                    "role": "window_level_phase_filter_QA",
                }
            )
        except Exception as exc:  # noqa: BLE001 - provider errors are audit data
            calls.append(
                {
                    "provider": "PyProBE",
                    "method": phase,
                    "status": "error",
                    "error": str(exc),
                    "source_interval": source_interval,
                    "role": "window_level_phase_filter_QA",
                }
            )
    return output


def _frame_source_interval(frame: pl.DataFrame) -> dict[str, Any]:
    """Return the exact selected canonical scope passed to a window-level provider call."""

    rows = frame["_source_row"].to_numpy()
    records = frame["record_index"].to_numpy() if "record_index" in frame.columns else rows
    times = frame["test_time_s"].cast(pl.Float64).to_numpy()
    return {
        "start_row": int(rows[0]),
        "end_row": int(rows[-1]),
        "start_record": int(records[0]),
        "end_record": int(records[-1]),
        "start_time_s": float(times[0]),
        "end_time_s": float(times[-1]),
    }


def _mode_for_segment(
    canonical: pl.DataFrame,
    py_frame: pl.DataFrame | None,
    segment: dict[str, Any],
    segments: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    mode_policy: dict[str, Any],
) -> tuple[str, dict[str, Any], list[str]]:
    start, end = segment["start"], segment["end"]
    if segment["phase"] in {"rest", "unknown"}:
        return "unmatched", {}, list(segment["flags"])
    if segment["phase"] == "dynamic":
        return "dynamic_current", {}, list(segment["flags"])
    if end - start < int(mode_policy["minimum_sample_count"]):
        flags = list(segment["flags"])
        if not {
            "fewer_than_three_samples",
            "fewer_than_mode_minimum_samples",
        }.intersection(flags):
            flags.append("fewer_than_mode_minimum_samples")
        return (
            "unmatched",
            {},
            flags,
        )
    sub = canonical.slice(start, end - start)
    current = sub["current_a"].cast(pl.Float64).to_numpy()
    time = sub["test_time_s"].cast(pl.Float64).to_numpy()
    mean_abs = float(np.nanmean(np.abs(current)))
    cv = float(np.nanstd(current) / max(abs(float(np.nanmean(current))), 1e-12))
    has_voltage = "voltage_v" in sub.columns
    if has_voltage:
        voltage = sub["voltage_v"].cast(pl.Float64, strict=False).to_numpy()
        finite_voltage = voltage[np.isfinite(voltage)]
        voltage_range = (
            float(np.max(finite_voltage) - np.min(finite_voltage)) if len(finite_voltage) else None
        )
        duration = max(float(time[-1] - time[0]), 1e-12)
        voltage_slope = (
            abs(float(voltage[-1] - voltage[0]) / duration)
            if np.isfinite(voltage[0]) and np.isfinite(voltage[-1])
            else None
        )
    else:
        voltage_range = None
        voltage_slope = None
    abs_current = np.abs(current[np.isfinite(current)])
    taper_ratio = (
        float(abs_current[-1] / max(abs_current[0], 1e-12)) if len(abs_current) else np.inf
    )
    taper_noise_tolerance = (
        max(
            float(mode_policy["cv_taper_noise_absolute_floor_a"]),
            float(mode_policy["cv_taper_noise_relative_factor"]) * float(np.max(abs_current)),
        )
        if len(abs_current)
        else float(mode_policy["cv_taper_noise_absolute_floor_a"])
    )
    nonincreasing_fraction = (
        float(np.mean(np.diff(abs_current) <= taper_noise_tolerance))
        if len(abs_current) > 1
        else 0.0
    )

    candidate_counts: dict[str, int | None] = {"constant_current": None, "constant_voltage": None}
    py_sub = py_frame.slice(start, end - start) if py_frame is not None else None
    exp = None
    provider_error = False
    for name, column in PYPROBE_MODE_COLUMNS.items():
        call = {"provider": "PyProBE", "method": name, "source_interval": segment["source_interval"]}
        try:
            if py_sub is None:
                call.update(status="not_invoked", reason="missing_required_channel:voltage_v")
            elif not _pyprobe_modal_reference_defined(py_sub, column):
                call.update(status="not_invoked", reason=PYPROBE_MODE_UNDEFINED)
            else:
                if exp is None:
                    exp = pyprobe_experiment(py_sub)
                candidate_counts[name] = int(getattr(exp, name)().data.height)
                call.update(status="ok", rows=candidate_counts[name])
        except Exception as exc:  # noqa: BLE001 - isolate each provider failure for the audit
            provider_error = True
            call.update(status="error", error=str(exc))
        calls.append(call)

    if provider_error:
        return (
            "unmatched",
            {"pyprobe_candidate_rows": candidate_counts},
            ["provider_error"],
        )

    if (
        py_frame is not None
        and candidate_counts["constant_voltage"] is not None
        and candidate_counts["constant_voltage"] > 0
        and voltage_range is not None
        and voltage_range <= float(mode_policy["cv_voltage_range_limit_v"])
        and voltage_slope is not None
        and voltage_slope <= float(mode_policy["cv_voltage_slope_limit_v_per_s"])
        and taper_ratio <= float(mode_policy["cv_taper_ratio_limit"])
        and nonincreasing_fraction >= float(mode_policy["cv_nonincreasing_fraction_min"])
    ):
        mode = "constant_voltage_like"
    elif (
        (
            py_frame is None
            or (
                candidate_counts["constant_current"] is not None
                and candidate_counts["constant_current"] > 0
            )
        )
        and mean_abs > float(mode_policy["rest_current_threshold_a"])
        and cv <= float(mode_policy["cc_current_cv_limit"])
        and np.all(np.sign(current[np.isfinite(current)]) == np.sign(np.nanmean(current)))
    ):
        mode = "constant_current_like"
    else:
        mode = "dynamic_current"
    return (
        mode,
        {
            "pyprobe_candidate_rows": candidate_counts,
            "mode_provider_branch": (
                "pyprobe_candidates_with_bfl_gates"
                if py_frame is not None
                else "bfl_current_shape_only"
            ),
            "current_coefficient_of_variation": json_number(cv),
            "voltage_range_v": json_number(voltage_range),
            "voltage_slope_v_per_s": json_number(voltage_slope),
            "current_taper_ratio": json_number(taper_ratio),
            "nonincreasing_current_fraction": json_number(nonincreasing_fraction),
            "taper_noise_tolerance_a": json_number(taper_noise_tolerance),
        },
        [],
    )


def _window_summary_record(
    frame: pl.DataFrame,
    phases: list[dict[str, Any]],
    mode_records: list[dict[str, Any]],
    config: AnalysisConfig,
    cell_id: str,
    cycle_id: int | None,
    *,
    pyprobe_available: bool,
    mode_policy: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate thousands of segments into one LLM-ready operating fingerprint."""

    phase_names = ("charge", "discharge", "dynamic", "rest", "unknown")
    mode_names = (
        "constant_current_like",
        "constant_voltage_like",
        "dynamic_current",
        "unmatched",
    )
    phase_duration = {
        name: float(sum(item["duration_s"] for item in phases if item["phase"] == name))
        for name in phase_names
    }
    phase_count = {name: sum(item["phase"] == name for item in phases) for name in phase_names}
    mode_duration = {
        name: float(
            sum(
                record["metrics"]["duration"]["value"] or 0.0
                for record in mode_records
                if record["attributes"]["mode"] == name
            )
        )
        for name in mode_names
    }
    mode_count = {
        name: sum(record["attributes"]["mode"] == name for record in mode_records)
        for name in mode_names
    }
    total_duration = float(sum(phase_duration.values()))
    active_duration = phase_duration["charge"] + phase_duration["discharge"] + phase_duration["dynamic"]
    active_mode_duration = {
        name: float(
            sum(
                record["metrics"]["duration"]["value"] or 0.0
                for record in mode_records
                if record["attributes"]["mode"] == name
                and record["attributes"]["phase"] in {"charge", "discharge", "dynamic"}
            )
        )
        for name in mode_names
    }
    comparable_modes = [
        name for name in mode_names if name != "unmatched" and active_mode_duration[name] > 0
    ]
    classified_active_duration = sum(
        active_mode_duration[name] for name in mode_names if name != "unmatched"
    )
    classified_active_fraction = (
        classified_active_duration / active_duration if active_duration else None
    )
    dominant_candidate = (
        max(comparable_modes, key=active_mode_duration.__getitem__) if comparable_modes else None
    )
    dominant_mode = (
        dominant_candidate
        if classified_active_fraction is not None
        and classified_active_fraction >= float(mode_policy["dominant_classified_fraction_min"])
        else None
    )
    active_durations = [item["duration_s"] for item in phases if item["phase"] != "rest"]
    rows = frame["_source_row"].to_numpy()
    time = frame["test_time_s"].cast(pl.Float64).to_numpy()
    current = frame["current_a"].cast(pl.Float64, strict=False).to_numpy()
    edges, clocks = step_support(frame)
    dt = np.diff(edges)
    current_interval_valid = np.isfinite(dt) & (dt > 0) & np.isfinite(current)
    charge_mask = current_interval_valid & (current > config.rest_current_threshold_a)
    discharge_mask = current_interval_valid & (current < -config.rest_current_threshold_a)
    areas = step_areas(time, current, dt, clocks, current, config.rest_current_threshold_a)
    charge_throughput = float(np.sum(areas[charge_mask]) / 3600)
    discharge_throughput = float(-np.sum(areas[discharge_mask]) / 3600)
    current_intervals = previous_intervals(
        time,
        np.abs(current),
        support=edges,
        sampling_interval_outlier_factor=config.sampling_interval_outlier_factor,
    )
    current_summary = weighted_summary(current_intervals)
    has_voltage = "voltage_v" in frame.columns
    if has_voltage:
        voltage = frame["voltage_v"].cast(pl.Float64, strict=False).to_numpy()
        voltage_interval_valid = current_interval_valid & np.isfinite(voltage)
        energy = step_areas(time, np.abs(current * voltage), dt, clocks, current, config.rest_current_threshold_a)
        energy_throughput = float(np.sum(energy[voltage_interval_valid]) / 3600) if np.any(voltage_interval_valid) else None
        voltage_intervals = previous_intervals(
            time,
            voltage,
            support=edges,
            sampling_interval_outlier_factor=config.sampling_interval_outlier_factor,
        )
        voltage_summary = weighted_summary(voltage_intervals)
        power_intervals = previous_intervals(
            time,
            np.abs(current * voltage),
            support=edges,
            sampling_interval_outlier_factor=config.sampling_interval_outlier_factor,
        )
        power_summary = weighted_summary(power_intervals)
        voltage_reason = (
            None
            if voltage_intervals.included_duration_s > 0
            else "voltage_channel_has_no_usable_intervals"
        )
    else:
        energy_throughput = None
        voltage_summary = {
            name: None for name in ("min", "max", "mean", "rms", "q05", "q50", "q95", "q99")
        }
        power_summary = dict(voltage_summary)
        voltage_reason = "missing_required_channel:voltage_v"
    current_squared_exposure = float(
        np.sum(np.square(current[current_interval_valid]) * dt[current_interval_valid])
        / 3600.0
    )
    temp_name = temperature_column(frame)
    if temp_name is not None:
        temperature = frame[temp_name].cast(pl.Float64, strict=False).to_numpy()
        temperature_intervals = previous_intervals(
            time,
            temperature,
            support=edges,
            sampling_interval_outlier_factor=config.sampling_interval_outlier_factor,
        )
        temperature_summary = weighted_summary(temperature_intervals)
        temperature_coverage = (
            temperature_intervals.included_duration_s / temperature_intervals.total_duration_s
            if temperature_intervals.total_duration_s
            else None
        )
        temperature_reason = (
            None
            if temperature_intervals.included_duration_s > 0
            else "temperature_channel_has_no_usable_intervals"
        )
    else:
        temperature_summary = {
            name: None for name in ("min", "max", "mean", "rms", "q05", "q50", "q95", "q99")
        }
        temperature_coverage = None
        temperature_reason = "missing_required_channel:temperature"
    source_records = frame["record_index"].to_numpy() if "record_index" in frame.columns else rows
    flags = sorted({flag for record in mode_records for flag in record["quality"]["flags"]})
    sequence_limit = 32
    operation_sequence = [
        {
            "segment_index": int(phase["segment_index"]),
            "source_step_index": phase.get("source_step_index"),
            "phase": phase["phase"],
            "mode": mode_record["attributes"]["mode"],
            "duration_s": phase["duration_s"],
            "phase_record_id": f"operation.phase_segment:{cycle_key(cycle_id)}:{phase['segment_index']}",
            "mode_record_id": f"operation.mode_segment:{cycle_key(cycle_id)}:{phase['segment_index']}",
        }
        for phase, mode_record in zip(phases, mode_records, strict=True)
    ]
    metrics = {
        "total_duration": metric(total_duration, "s"),
        "active_duration": metric(active_duration, "s"),
        "rest_fraction": metric(
            phase_duration["rest"] / total_duration if total_duration else None,
            "1",
        ),
        "charge_fraction": metric(
            phase_duration["charge"] / total_duration if total_duration else None,
            "1",
        ),
        "discharge_fraction": metric(
            phase_duration["discharge"] / total_duration if total_duration else None,
            "1",
        ),
        "dynamic_fraction": metric(
            phase_duration["dynamic"] / total_duration if total_duration else None,
            "1",
        ),
        "unknown_fraction": metric(
            phase_duration["unknown"] / total_duration if total_duration else None,
            "1",
        ),
        "phase_transition_count": metric(max(len(phases) - 1, 0), "1"),
        "phase_transitions_per_hour": metric(
            max(len(phases) - 1, 0) / (total_duration / 3600.0) if total_duration else None,
            "1/h",
        ),
        "active_segment_duration_q50": metric(
            json_number(np.quantile(active_durations, 0.5)) if active_durations else None,
            "s",
        ),
        "active_segment_duration_q95": metric(
            json_number(np.quantile(active_durations, 0.95)) if active_durations else None,
            "s",
        ),
        "classified_active_fraction": metric(classified_active_fraction, "1"),
        "dominant_mode_active_fraction": metric(
            active_mode_duration[dominant_mode] / active_duration
            if dominant_mode is not None and active_duration
            else None,
            "1",
        ),
        "charge_throughput": metric(charge_throughput, "Ah"),
        "discharge_throughput": metric(discharge_throughput, "Ah"),
        "capacity_throughput": metric(charge_throughput + discharge_throughput, "Ah"),
        "energy_throughput": metric(energy_throughput, "Wh", reason=voltage_reason),
        "absolute_current_q50": metric(current_summary["q50"], "A"),
        "absolute_current_q95": metric(current_summary["q95"], "A"),
        "absolute_power_q95": metric(power_summary["q95"], "W", reason=voltage_reason),
        "current_squared_exposure": metric(current_squared_exposure, "A^2 h"),
        "voltage_min": metric(voltage_summary["min"], "V", reason=voltage_reason),
        "voltage_q05": metric(voltage_summary["q05"], "V", reason=voltage_reason),
        "voltage_q50": metric(voltage_summary["q50"], "V", reason=voltage_reason),
        "voltage_q95": metric(voltage_summary["q95"], "V", reason=voltage_reason),
        "voltage_max": metric(voltage_summary["max"], "V", reason=voltage_reason),
        "temperature_min": metric(
            temperature_summary["min"],
            "degC",
            reason=temperature_reason,
        ),
        "temperature_q50": metric(
            temperature_summary["q50"],
            "degC",
            reason=temperature_reason,
        ),
        "temperature_q95": metric(
            temperature_summary["q95"],
            "degC",
            reason=temperature_reason,
        ),
        "temperature_max": metric(
            temperature_summary["max"],
            "degC",
            reason=temperature_reason,
        ),
        "temperature_duration_coverage": metric(
            temperature_coverage,
            "1",
            reason=temperature_reason,
        ),
    }
    for name in mode_names:
        metrics[f"{name}_active_fraction"] = metric(
            active_mode_duration[name] / active_duration if active_duration else None,
            "1",
        )
    return make_record(
        record_id=f"operation.window_summary:{cycle_key(cycle_id)}",
        record_type="operation.window_summary",
        cell_id=cell_id,
        cycle_scope=cycle_id,
        source_intervals=[
            {
                "start_row": int(rows[0]),
                "end_row": int(rows[-1]),
                "start_record": int(source_records[0]),
                "end_record": int(source_records[-1]),
                "start_time_s": float(time[0]),
                "end_time_s": float(time[-1]),
            }
        ],
        attributes={
            "phase_segment_counts": phase_count,
            "phase_durations_s": phase_duration,
            "mode_segment_counts": mode_count,
            "mode_durations_s": mode_duration,
            "active_mode_durations_s": active_mode_duration,
            "operation_sequence": operation_sequence if len(phases) <= sequence_limit else [],
            "operation_sequence_status": (
                "included" if len(phases) <= sequence_limit else "retrieve_segment_records"
            ),
            "operation_sequence_summary_limit": sequence_limit,
            "dominant_active_mode": dominant_mode,
            "dominant_active_mode_candidate": dominant_candidate,
            "dominant_mode_minimum_classified_active_fraction": (
                mode_policy["dominant_classified_fraction_min"]
            ),
            "reference_frame": {
                "current_sign": "charge-positive",
                "scope": "selected_representative_cycle"
                if cycle_id is not None
                else "complete_observation_window",
                "capacity_reference_ah": config.nominal_capacity_ah,
                "temperature_column": temp_name,
            },
            "confidence": {
                "level": "medium" if flags else "high",
                "basis": ["source_grounded_phase_segments", "duration_weighting", *flags],
                "not_a_probability": True,
            },
        },
        metrics=metrics,
        provider="PyProBE+BFL" if pyprobe_available else "BFL",
        method_name="source_grounded_operating_window_v1",
        provider_version=(
            f"PyProBE {pyprobe.__version__}; {PROVIDER_VERSION}" if pyprobe_available else PROVIDER_VERSION
        ),
        parameters={
            "rest_current_threshold_a": config.rest_current_threshold_a,
            "duration_weighting": True,
            "interval_semantics": INTEGRATION_BASIS,
            "mode_policy": mode_policy,
            "dominant_mode_minimum_classified_active_fraction": (
                mode_policy["dominant_classified_fraction_min"]
            ),
        },
        references=[
            PYPROBE_REFERENCE,
            "https://doi.org/10.1038/s41597-024-03831-x",
            "https://rovi-org.github.io/battery-data-toolkit/user-guide/post-processing/index.html",
        ],
        quality_status="warning" if flags else "ok",
        quality_flags=flags,
        interpretation_limits=[
            "The profile is a waveform fingerprint, not an inferred named protocol.",
            "Duration fractions describe the selected source scope and do not imply aging severity.",
        ],
    )


def _exposure_record(
    frame: pl.DataFrame,
    config: AnalysisConfig,
    cell_id: str,
    cycle_id: int | None,
) -> dict[str, Any]:
    time = frame["test_time_s"].cast(pl.Float64).to_numpy()
    current = frame["current_a"].cast(pl.Float64).to_numpy()
    edges, clocks = step_support(frame)
    intervals = previous_intervals(
        time,
        current,
        support=edges,
        sampling_interval_outlier_factor=(config.sampling_interval_outlier_factor),
    )
    summary = weighted_summary(intervals)
    absolute_intervals = previous_intervals(
        time,
        np.abs(current),
        support=edges,
        sampling_interval_outlier_factor=(config.sampling_interval_outlier_factor),
    )
    absolute_summary = weighted_summary(absolute_intervals)
    valid = intervals.valid
    areas = step_areas(time, np.abs(current), intervals.durations_s, clocks, current, config.rest_current_threshold_a)
    throughput = float(np.sum(areas[valid]) / 3600) if np.any(valid) else None
    duration = float(np.sum(intervals.durations_s[valid])) if np.any(valid) else 0.0
    charge_duration = float(
        np.sum(intervals.durations_s[valid & (intervals.values > config.rest_current_threshold_a)])
    )
    discharge_duration = float(
        np.sum(intervals.durations_s[valid & (intervals.values < -config.rest_current_threshold_a)])
    )
    rest_duration = max(duration - charge_duration - discharge_duration, 0.0)
    flags: list[str] = []
    if intervals.excluded_duration_s:
        flags.append("excluded_non_finite_duration")
    if intervals.non_positive_interval_count:
        flags.append("non_positive_time_intervals")
    if intervals.sampling_interval_outlier_count:
        flags.append("sampling_interval_outlier")

    absolute_q99 = weighted_quantile(np.abs(intervals.values), intervals.durations_s, [0.99])[0]
    isolated_max = False
    if np.isfinite(absolute_q99):
        indexes = np.flatnonzero(np.abs(current) >= absolute_q99)
        runs = np.split(indexes, np.where(np.diff(indexes) > 1)[0] + 1)
        isolated_max = any(
            len(run) == 1 and np.isclose(abs(current[run[0]]), np.nanmax(np.abs(current)))
            for run in runs
            if len(run)
        )

    metrics = {name: metric(value, "A") for name, value in summary.items()}
    metrics.update(
        {
            **{
                f"absolute_current_{name}": metric(value, "A")
                for name, value in absolute_summary.items()
            },
            "capacity_throughput": metric(throughput, "Ah"),
            "included_duration": metric(intervals.included_duration_s, "s"),
            "excluded_duration": metric(intervals.excluded_duration_s, "s"),
            "sampling_interval_outlier_count": metric(
                intervals.sampling_interval_outlier_count, "1"
            ),
            "sampling_interval_outlier_duration": metric(
                intervals.sampling_interval_outlier_duration_s, "s"
            ),
            "maximum_sampling_interval_outlier": metric(
                intervals.max_sampling_interval_outlier_s, "s"
            ),
            "charge_duration": metric(charge_duration, "s"),
            "discharge_duration": metric(discharge_duration, "s"),
            "rest_duration": metric(rest_duration, "s"),
            "charge_fraction": metric(charge_duration / duration if duration else None, "1"),
            "discharge_fraction": metric(discharge_duration / duration if duration else None, "1"),
            "rest_fraction": metric(rest_duration / duration if duration else None, "1"),
        }
    )
    if config.nominal_capacity_ah:
        for name in ("mean", "rms", "q05", "q50", "q95", "q99"):
            metrics[f"c_rate_{name}"] = metric(
                float(absolute_summary[name]) / config.nominal_capacity_ah
                if absolute_summary[name] is not None
                else None,
                "1/h",
            )
    rows = frame["_source_row"].to_numpy()
    source_records = frame["record_index"].to_numpy() if "record_index" in frame.columns else rows
    return make_record(
        record_id=f"operation.exposure_summary:{cycle_key(cycle_id)}",
        record_type="operation.exposure_summary",
        cell_id=cell_id,
        cycle_scope=cycle_id,
        source_intervals=[
            {
                "start_row": int(rows[0]),
                "end_row": int(rows[-1]),
                "start_record": int(source_records[0]),
                "end_record": int(source_records[-1]),
                "start_time_s": float(time[0]),
                "end_time_s": float(time[-1]),
            }
        ],
        attributes={
            "isolated_single_point_maximum": isolated_max,
            "sampling_interval_outliers": [
                {
                    "start_record": int(source_records[i]),
                    "end_record": int(source_records[i + 1]),
                    "start_time_s": float(time[i]),
                    "end_time_s": float(time[i + 1]),
                }
                for i in intervals.outlier_indices
            ],
        },
        metrics=metrics,
        provider="BFL",
        method_name="duration_weighted_exposure_v2",
        provider_version=PROVIDER_VERSION,
        parameters={
            "interval_semantics": INTEGRATION_BASIS,
            "sampling_interval_outlier_factor": (config.sampling_interval_outlier_factor),
            "sampling_interval_outlier_detection": (
                "isolated_interval_vs_nearest_positive_neighbors_v1"
            ),
            "sampling_interval_outliers_included_in_integrals": True,
        },
        references=["https://numpy.org/doc/stable/reference/generated/numpy.histogram.html"],
        quality_status="warning" if flags else "ok",
        quality_flags=flags,
        interpretation_limits=["Exposure statistics describe only the selected source scope."],
    )

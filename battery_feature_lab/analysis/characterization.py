"""Short-window operating and electrochemical response summaries."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import polars as pl
import pyprobe

from battery_feature_lab._version import PROVIDER_VERSION
from battery_feature_lab.analysis.numerics import (
    json_number,
    previous_intervals,
    weighted_quantile,
)
from battery_feature_lab.analysis.schema import (
    ANALYSIS_POLICY_VERSION,
    AnalysisConfig,
    cycle_key,
    make_record,
    metric,
    seconds_label,
)
from battery_feature_lab.timing import INTEGRATION_BASIS, step_areas, step_support

PYPROBE_REFERENCE = "https://doi.org/10.21105/joss.07474"


def _tester_total(frame: pl.DataFrame, column: str) -> tuple[float | None, str | None]:
    """The total a directional tester counter recorded over the window, and the reason when there is none.

    Increments are summed. A decrease restarts the sum where the step or cycle number changes (a tester
    schedule can reset its counters there); a decrease inside a step means the counter did not follow this
    direction, so no total is given. When the window starts the file, the first reading is included: the
    tester counts from its step origin, before the first logged record. A later window cannot tell its first
    reading from charge counted before it, so it starts from that reading.
    """
    if column not in frame.columns:
        return None, "channel_absent"
    values = frame[column].cast(pl.Float64, strict=False).to_numpy()
    if values.size < 2 or not np.all(np.isfinite(values)):
        return None, "counter_has_missing_values"
    steps = np.diff(values)
    boundary = np.zeros(steps.size, dtype=bool)
    for name in ("step_index", "cycle_index"):
        if name in frame.columns:
            index = frame[name].cast(pl.Float64, strict=False).to_numpy()
            known = np.isfinite(index) & (index >= 0)
            boundary |= known[1:] & known[:-1] & (index[1:] != index[:-1])
    decrease = steps < -1e-9
    reset = boundary & decrease
    if np.any(decrease & ~reset):
        return None, "counter_decreases_within_step"
    first = values[0] if "_source_row" not in frame.columns or frame["_source_row"][0] == 0 else 0.0
    return float(first + np.sum(np.where(reset, values[1:], np.maximum(steps, 0.0)))), None


def analyze_directional_energy(
    frame: pl.DataFrame,
    *,
    config: AnalysisConfig,
    cell_id: str,
    cycle_id: int | None,
) -> dict[str, Any]:
    """Summarize directional charge, energy, voltage, and power without cycle claims."""

    selected = _select_cycle(frame, cycle_id)
    if selected.height < 2:
        return _unavailable_directional_record(cell_id, cycle_id, "fewer_than_two_samples")
    time = selected["test_time_s"].cast(pl.Float64).to_numpy()
    current = selected["current_a"].cast(pl.Float64).to_numpy()
    voltage = selected["voltage_v"].cast(pl.Float64).to_numpy()
    edges, clocks = step_support(selected)
    intervals = previous_intervals(
        time,
        current,
        support=edges,
        sampling_interval_outlier_factor=(config.sampling_interval_outlier_factor),
    )
    dt = intervals.durations_s
    held_current = current
    held_voltage = voltage
    positive_time = np.isfinite(dt) & (dt > 0)
    joint = positive_time & np.isfinite(held_current) & np.isfinite(held_voltage)
    charge = joint & (held_current > config.rest_current_threshold_a)
    discharge = joint & (held_current < -config.rest_current_threshold_a)
    active = charge | discharge

    measured_current = np.where(np.isfinite(voltage), current, np.nan)
    ah = step_areas(time, measured_current, dt, clocks, current, config.rest_current_threshold_a) / 3600
    basis = "step_clock_trapezoid" if any(v is not None for v in clocks.values()) else "previous_value_zoh"
    wh = step_areas(time, current * voltage, dt, clocks, current, config.rest_current_threshold_a) / 3600
    charge_ah, discharge_ah = _sum(ah[charge]), -_sum(ah[discharge])
    charge_wh, discharge_wh = _sum(wh[charge]), -_sum(wh[discharge])
    charge_voltage = charge_wh / charge_ah if charge_ah > 0 else None
    discharge_voltage = discharge_wh / discharge_ah if discharge_ah > 0 else None
    voltage_gap = (
        charge_voltage - discharge_voltage
        if charge_voltage is not None and discharge_voltage is not None
        else None
    )
    maximum_throughput = max(charge_ah, discharge_ah)
    balance = min(charge_ah, discharge_ah) / maximum_throughput if maximum_throughput > 0 else None
    balance_min = config.policy("directional_balance_min")
    balanced = balance is not None and balance >= balance_min
    energy_return = discharge_wh / charge_wh if balanced and charge_wh > 0 else None
    voltage_quantiles = weighted_quantile(held_voltage[joint], dt[joint], [0.05, 0.5, 0.95])
    power_quantile = weighted_quantile(
        np.abs(held_voltage[active] * held_current[active]),
        dt[active],
        [0.95],
    )[0]
    total_positive_duration = float(np.sum(dt[positive_time]))
    included_duration = float(np.sum(dt[joint]))
    excluded_duration = max(total_positive_duration - included_duration, 0.0)
    flags: list[str] = []
    if excluded_duration > 0:
        flags.append("excluded_non_finite_voltage_or_current_duration")
    if intervals.sampling_interval_outlier_count:
        flags.append("sampling_interval_outlier")
    if charge_ah <= 0 or discharge_ah <= 0:
        flags.append("charge_or_discharge_direction_missing")
    if balance is not None and not balanced:
        flags.append("directional_throughput_imbalance")
    tester = {direction: _tester_total(selected, f"{direction}_capacity_ah") for direction in ("charge", "discharge")}
    for direction, integral in (("charge", charge_ah), ("discharge", discharge_ah)):
        total = tester[direction][0]
        if total is not None and abs(integral - total) > max(
            config.policy("capacity_agreement_fraction") * total, config.policy("counter_agreement_floor_ah")
        ):
            flags.append(f"{direction}_throughput_differs_from_tester_counter")

    rows = selected["_source_row"].to_numpy()
    source_records = (
        selected["record_index"].to_numpy() if "record_index" in selected.columns else rows
    )
    return make_record(
        record_id=f"response.directional_energy_summary:{cycle_key(cycle_id)}",
        record_type="response.directional_energy_summary",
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
            "balanced_window_threshold": balance_min,
            "current_sign": "charge-positive",
            "interval_semantics": INTEGRATION_BASIS,
            "estimated_step_heads_s": float(np.sum(time - edges[:-1])),
            "rejected_step_clocks": sum(v is None for v in clocks.values()),
            "reference_frame": {
                "current_sign": "charge-positive",
                "scope": "selected_representative_cycle"
                if cycle_id is not None
                else "complete_observation_window",
                "state_axis": "observed_time",
            },
            "confidence": {
                "level": "medium" if flags else "high",
                "basis": ["finite_voltage_current_intervals", basis, *flags],
                "not_a_probability": True,
            },
        },
        metrics={
            "tester_charge_throughput": metric(tester["charge"][0], "Ah", reason=tester["charge"][1]),
            "tester_discharge_throughput": metric(tester["discharge"][0], "Ah", reason=tester["discharge"][1]),
            "zoh_charge_throughput": metric(_sum(current[charge] * dt[charge]) / 3600, "Ah"),
            "zoh_discharge_throughput": metric(-_sum(current[discharge] * dt[discharge]) / 3600, "Ah"),
            "charge_throughput": metric(charge_ah, "Ah"),
            "discharge_throughput": metric(discharge_ah, "Ah"),
            "net_capacity_change": metric(charge_ah - discharge_ah, "Ah"),
            "charge_energy": metric(charge_wh, "Wh"),
            "discharge_energy": metric(discharge_wh, "Wh"),
            "charge_mean_voltage": metric(charge_voltage, "V"),
            "discharge_mean_voltage": metric(discharge_voltage, "V"),
            "directional_mean_voltage_gap": metric(voltage_gap, "V"),
            "charge_discharge_throughput_balance": metric(balance, "1"),
            "balanced_window_energy_return_ratio": metric(
                energy_return,
                "1",
                status="ok" if energy_return is not None else "not_computable",
                reason=(
                    None
                    if energy_return is not None
                    else "charge and discharge throughput are not both present and balanced within 5%"
                ),
            ),
            "voltage_time_q05": metric(json_number(voltage_quantiles[0]), "V"),
            "voltage_time_q50": metric(json_number(voltage_quantiles[1]), "V"),
            "voltage_time_q95": metric(json_number(voltage_quantiles[2]), "V"),
            "absolute_power_time_q95": metric(json_number(power_quantile), "W"),
            "included_duration": metric(included_duration, "s"),
            "excluded_duration": metric(excluded_duration, "s"),
            "sampling_interval_outlier_count": metric(
                intervals.sampling_interval_outlier_count, "1"
            ),
            "sampling_interval_outlier_duration": metric(
                intervals.sampling_interval_outlier_duration_s, "s"
            ),
            "maximum_sampling_interval_outlier": metric(
                intervals.max_sampling_interval_outlier_s, "s"
            ),
        },
        provider="BFL",
        method_name="directional_step_integrals_energy_voltage_v2",
        provider_version=PROVIDER_VERSION,
        parameters={
            "rest_current_threshold_a": config.rest_current_threshold_a,
            "sampling_interval_outlier_factor": (config.sampling_interval_outlier_factor),
            "sampling_interval_outlier_detection": (
                "isolated_interval_vs_nearest_positive_neighbors_v1"
            ),
            "sampling_interval_outliers_included_in_integrals": True,
            "analysis_policy_version": ANALYSIS_POLICY_VERSION,
            "balanced_window_minimum_throughput_ratio": balance_min,
        },
        references=[
            "https://doi.org/10.1038/s41597-024-03831-x",
            "https://rovi-org.github.io/battery-data-toolkit/user-guide/post-processing/index.html",
        ],
        applicability_status=(
            "applicable" if charge_ah > 0 or discharge_ah > 0 else "not_computable"
        ),
        applicability_reasons=([] if charge_ah > 0 or discharge_ah > 0 else ["no_active_current"]),
        quality_status="warning" if flags else "ok",
        quality_flags=flags,
        interpretation_limits=[
            "Directional totals describe the selected observation window, not a complete cycle.",
            "The directional mean-voltage gap combines polarization with any charge/discharge state-window mismatch.",
            "The balanced-window energy return ratio is descriptive and is not reported as cycle efficiency.",
        ],
    )


def analyze_relaxation_summary(
    rest_records: list[dict[str, Any]],
    *,
    config: AnalysisConfig,
    cell_id: str,
    cycle_id: int | None,
) -> dict[str, Any]:
    """Summarize load-conditioned fixed-time voltage recovery."""

    all_rests = [
        record for record in rest_records if record["record_type"] == "response.rest_and_thermal"
    ]
    applicable_rests = [
        record
        for record in all_rests
        if record["source_intervals"] and record["applicability"]["status"] == "applicable"
    ]
    rests = [
        record
        for record in applicable_rests
        if record["attributes"].get("previous_phase") in {"charge", "discharge"}
    ]
    rejection_counts = Counter(
        reason
        for record in all_rests
        if record["applicability"]["status"] != "applicable"
        for reason in record["applicability"]["reasons"]
    )
    metrics: dict[str, dict[str, Any]] = {
        "rest_segment_count": metric(len(applicable_rests), "1"),
        "phase_conditioned_rest_segment_count": metric(len(rests), "1"),
        "unconditioned_rest_segment_count": metric(len(applicable_rests) - len(rests), "1"),
        "rejected_rest_segment_count": metric(len(all_rests) - len(applicable_rests), "1"),
    }
    source_intervals: list[dict[str, Any]] = []
    contributing_counts: dict[str, dict[str, int]] = {}
    any_phase_conditioned_sufficient = False
    flags = sorted(
        {
            flag
            for record in rests
            for flag in record["quality"]["flags"]
            if not flag.startswith("temperature_")
        }
    )
    if rejection_counts:
        flags.append("rest_segments_rejected")
    minimum_count = int(config.policy("relaxation_summary_min_count"))
    for checkpoint in config.relaxation_checkpoints_s:
        checkpoint_label = seconds_label(checkpoint)
        name = f"voltage_change_at_{checkpoint_label}s"
        eligible = [
            record
            for record in rests
            if record["metrics"].get(name, {}).get("status") == "ok"
            and record["metrics"][name]["value"] is not None
        ]
        values = np.asarray([record["metrics"][name]["value"] for record in eligible], dtype=float)
        source_intervals.extend(
            interval for record in eligible for interval in record["source_intervals"]
        )
        metrics[f"eligible_rest_count_{checkpoint_label}s"] = metric(len(values), "1")
        metrics[f"absolute_voltage_change_q50_{checkpoint_label}s"] = _quantile_metric(
            np.abs(values), 0.5, minimum_count=minimum_count
        )
        metrics[f"absolute_voltage_change_q95_{checkpoint_label}s"] = _quantile_metric(
            np.abs(values), 0.95, minimum_count=minimum_count
        )

        recoveries: list[float] = []
        counts = {"after_charge": 0, "after_discharge": 0, "other": 0}
        for record in eligible:
            delta = float(record["metrics"][name]["value"])
            previous = record["attributes"].get("previous_phase")
            if previous == "charge":
                recoveries.append(-delta)
                counts["after_charge"] += 1
            elif previous == "discharge":
                recoveries.append(delta)
                counts["after_discharge"] += 1
            else:
                counts["other"] += 1
        recovery_array = np.asarray(recoveries, dtype=float)
        any_phase_conditioned_sufficient |= len(recovery_array) >= minimum_count
        metrics[f"polarization_recovery_q50_{checkpoint_label}s"] = _quantile_metric(
            recovery_array, 0.5, minimum_count=minimum_count
        )
        metrics[f"positive_recovery_fraction_{checkpoint_label}s"] = metric(
            (
                float(np.mean(recovery_array > 0))
                if len(recovery_array) >= minimum_count
                else None
            ),
            "1",
            status=("ok" if len(recovery_array) >= minimum_count else "not_computable"),
            reason=(
                None
                if len(recovery_array) >= minimum_count
                else "insufficient_phase_conditioned_rests_for_policy"
            ),
        )
        contributing_counts[f"{checkpoint_label}s"] = counts
        if len(values) < minimum_count:
            flags.append(f"insufficient_rests_reaching_{checkpoint_label}s")

    preceding_current = np.abs(_metric_values(rests, "preceding_load_median_current"))
    preceding_duration = _metric_values(rests, "preceding_load_duration")
    metrics["absolute_preceding_load_current_q50"] = _quantile_metric_with_unit(
        preceding_current,
        0.5,
        minimum_count=minimum_count,
        unit="A",
    )
    metrics["preceding_load_duration_q50"] = _quantile_metric_with_unit(
        preceding_duration,
        0.5,
        minimum_count=minimum_count,
        unit="s",
    )
    preceding_mode_counts = Counter(
        record["attributes"].get("preceding_mode") or "unavailable" for record in rests
    )
    member_summaries = []
    for record in rests:
        voltage_changes = {
            f"{seconds_label(checkpoint)}s": record["metrics"].get(
                f"voltage_change_at_{seconds_label(checkpoint)}s", metric(None, "V")
            )
            for checkpoint in config.relaxation_checkpoints_s
        }
        member_summaries.append(
            {
                "record_id": record["record_id"],
                "previous_phase": record["attributes"].get("previous_phase"),
                "preceding_mode": record["attributes"].get("preceding_mode"),
                "preceding_segment_id": record["attributes"].get("preceding_segment_id"),
                "preceding_load_median_current": record["metrics"].get(
                    "preceding_load_median_current", metric(None, "A")
                ),
                "preceding_load_duration": record["metrics"].get(
                    "preceding_load_duration", metric(None, "s")
                ),
                "rest_duration": record["metrics"].get("duration", metric(None, "s")),
                "temperature_baseline": record["metrics"].get(
                    "temperature_baseline", metric(None, "degC")
                ),
                "temperature_rise": record["metrics"].get("temperature_rise", metric(None, "degC")),
                "voltage_changes": voltage_changes,
            }
        )
    has_individual_response = bool(rests)

    return make_record(
        record_id=f"response.relaxation_signature:{cycle_key(cycle_id)}",
        record_type="response.relaxation_signature",
        cell_id=cell_id,
        cycle_scope=cycle_id,
        source_intervals=_unique_intervals(source_intervals),
        attributes={
            "contributing_counts_by_previous_phase": contributing_counts,
            "member_record_ids": [record["record_id"] for record in rests],
            "member_summaries": member_summaries,
            "rejection_counts_by_reason": dict(sorted(rejection_counts.items())),
            "contributing_counts_by_preceding_mode": dict(sorted(preceding_mode_counts.items())),
            "recovery_sign_convention": (
                "-delta_v after charge; +delta_v after discharge; positive means relaxation toward the pre-load direction"
            ),
            "reference_frame": {
                "voltage_reference": "first_observed_rest_sample",
                "population": "rests_immediately_following_observed_charge_or_discharge",
                "preceding_phase_required": True,
                "equilibrium_assumed": False,
            },
            "confidence": {
                "level": (
                    "not_computable"
                    if not has_individual_response
                    else "medium"
                    if not any_phase_conditioned_sufficient
                    else "medium"
                    if flags
                    else "high"
                ),
                "basis": ["observed_rest", "fixed_time_checkpoints", *flags],
                "not_a_probability": True,
            },
        },
        metrics=metrics,
        provider="PyProBE+BFL",
        method_name="phase_conditioned_rest_voltage_recovery_v1",
        provider_version=f"PyProBE {pyprobe.__version__}; {PROVIDER_VERSION}",
        parameters={
            "analysis_policy_version": ANALYSIS_POLICY_VERSION,
            "checkpoints_s": list(config.relaxation_checkpoints_s),
            "minimum_rest_count": minimum_count,
        },
        references=[
            PYPROBE_REFERENCE,
            "https://doi.org/10.1038/s41467-022-29837-w",
        ],
        applicability_status=(
            "applicable"
            if any_phase_conditioned_sufficient
            else "partial"
            if has_individual_response
            else "not_computable"
        ),
        applicability_reasons=(
            []
            if any_phase_conditioned_sufficient
            else ["insufficient_phase_conditioned_rests_at_all_checkpoints"]
            if has_individual_response
            else ["no_rest_immediately_following_charge_or_discharge"]
        ),
        quality_status="warning" if flags else "ok",
        quality_flags=flags,
        interpretation_limits=[
            "Voltage recovery is a terminal response and is not an equilibrium-potential measurement.",
            "Recovery magnitude mixes ohmic, kinetic, diffusion, thermal, and state-window effects.",
            "Initial or otherwise unconditioned rests are excluded from response aggregates and remain available as individual rest evidence.",
        ],
    )


def _select_cycle(frame: pl.DataFrame, cycle_id: int | None) -> pl.DataFrame:
    if cycle_id is None or "cycle_index" not in frame.columns:
        return frame.sort("test_time_s", maintain_order=True)
    return frame.filter(pl.col("cycle_index") == cycle_id).sort("test_time_s", maintain_order=True)


def _sum(values: np.ndarray) -> float:
    return float(np.sum(values)) if len(values) else 0.0


def _quantile_metric(values: np.ndarray, quantile: float, *, minimum_count: int) -> dict[str, Any]:
    enough = len(values) >= minimum_count
    return metric(
        json_number(np.quantile(values, quantile)) if enough else None,
        "V",
        status="ok" if enough else "not_computable",
        reason=None if enough else f"fewer_than_{minimum_count}_eligible_rests",
    )


def _quantile_metric_with_unit(
    values: np.ndarray,
    quantile: float,
    *,
    minimum_count: int,
    unit: str,
) -> dict[str, Any]:
    enough = len(values) >= minimum_count
    return metric(
        json_number(np.quantile(values, quantile)) if enough else None,
        unit,
        status="ok" if enough else "not_computable",
        reason=None if enough else f"fewer_than_{minimum_count}_eligible_values",
    )


def _metric_values(
    records: list[dict[str, Any]], name: str, *, positive: bool = False
) -> np.ndarray:
    values = np.asarray(
        [
            record["metrics"][name]["value"]
            for record in records
            if name in record["metrics"] and record["metrics"][name]["value"] is not None
        ],
        dtype=float,
    )
    values = values[np.isfinite(values)]
    return values[values > 0] if positive else values


def _unique_intervals(intervals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for interval in intervals:
        key = (
            interval.get("start_row"),
            interval.get("end_row"),
            interval.get("start_time_s"),
            interval.get("end_time_s"),
        )
        if key not in seen:
            seen.add(key)
            output.append(interval)
    return output


def _unavailable_directional_record(
    cell_id: str, cycle_id: int | None, reason: str
) -> dict[str, Any]:
    return make_record(
        record_id=f"response.directional_energy_summary:{cycle_key(cycle_id)}",
        record_type="response.directional_energy_summary",
        cell_id=cell_id,
        cycle_scope=cycle_id,
        source_intervals=[],
        provider="BFL",
        method_name="directional_step_integrals_energy_voltage_v2",
        provider_version=PROVIDER_VERSION,
        applicability_status="not_computable",
        applicability_reasons=[reason],
        quality_status="warning",
        quality_flags=["input_not_eligible"],
        interpretation_limits=[
            "No directional response was inferred without eligible measurements."
        ],
    )



"""Records for the test structure of a whole file: pulse blocks, GITT, low-rate runs, the
state-of-charge basis, and the fixed-time 0.1 s DC resistance of every pulse.

BFL fits no equivalent circuit and builds no open-circuit-voltage curve."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from battery_feature_lab.analysis import test_structure as ts
from battery_feature_lab.analysis.pulse_dcir import (
    DCIR_TIME_S,
    HPPC_PAPER,
    HPPC_REFERENCE,
    REST_BASELINE_WINDOW_S,
    pulse_checkpoint,
)
from battery_feature_lab.analysis.schema import AnalysisConfig, make_record, metric

_LIMITS = [
    "Thresholds are first choices awaiting domain review; every record lists the ones it used.",
    "A step is a pulse test only if equal-duration steps repeat; a single step is never accepted.",
]
_GITT_LIMITS = [
    "after_step 0 is the rest before step 1; after_step k the rest after step k.",
    "voltage_v is the last rest sample; end drift shows a rest that had not settled.",
    "Charge and discharge titrations are separate tables; hysteresis is not removed.",
    "No diffusion coefficient: it needs electrode geometry the time series does not hold.",
]
_PARAMETER_KEYS = (
    "pulse_max_capacity_fraction", "pulse_min_samples", "pulse_min_group_size",
    "pulse_duration_relative_tolerance", "pulse_block_gap_capacity_fraction",
    "pulse_rise_tolerance", "pulse_rise_max_fraction",
    "gitt_step_capacity_fraction_min", "gitt_step_capacity_fraction_max",
    "gitt_rest_to_step_ratio_min", "gitt_overlap_min_rest_to_step_ratio",
    "gitt_overlap_max_c_rate", "gitt_min_steps", "low_rate_max_c_rate",
    "low_rate_min_capacity_fraction", "voltage_limit_tolerance_v",
    "soc_anchor_min_run_fraction", "capacity_agreement_fraction",
)


def _interval(signal: dict[str, Any], start: int, end: int, role: str) -> dict[str, Any]:
    segs = signal["segments"]
    first = next(s for s in segs if s["start"] <= start < s["end"])
    last = next(s for s in segs if s["start"] < end <= s["end"])
    a, b = first["source_interval"], last["source_interval"]
    return {
        "start_row": int(a["start_row"]),
        "end_row": int(b["end_row"]),
        "start_record": int(a["start_record"]),
        "end_record": int(b["end_record"]),
        "start_time_s": float(a["start_time_s"]),
        "end_time_s": float(b["end_time_s"]),
        "end_sample_time_s": float(b["end_sample_time_s"]),
        "end_time_semantics": b["end_time_semantics"],
        "role": role,
    }


def _summary(name: str, values: list[float], unit: str) -> dict[str, Any]:
    """Flat metrics ``<name>_min``, ``<name>_median`` and ``<name>_max``: the schema allows no nesting."""

    arr = np.asarray(values, dtype=float)
    return {
        f"{name}_min": metric(float(arr.min()), unit),
        f"{name}_median": metric(float(np.median(arr)), unit),
        f"{name}_max": metric(float(arr.max()), unit),
    }


def analyze_test_structure(
    frame: pl.DataFrame,
    config: AnalysisConfig,
    *,
    cell_id: str,
) -> list[dict[str, Any]]:
    """Find the tests in the file and the fits they support. Needs voltage and current."""

    signal = ts.build_signal(frame, config)
    runs = ts.merge_runs(signal)
    limits = ts.voltage_limits(
        runs, config.voltage_limits_v, config.policy("voltage_limit_tolerance_v")
    )
    basis = ts.soc_basis(
        signal, runs, limits, config.nominal_capacity_ah,
        config.policy("soc_anchor_min_run_fraction"),
    )
    c_ref = basis["reference_capacity_ah"]
    gitt = ts.find_gitt(signal, c_ref, config)
    pulses = ts.find_pulses(
        signal, c_ref, config, cutoff=limits,
        gitt_steps=frozenset(step["segment"] for group in gitt for step in group),
    )
    basis["quality_flags"] = _capacity_flags(basis, config.policy("capacity_agreement_fraction"))
    low_rate = ts.find_low_rate_runs(runs, c_ref, config)
    tables = [ts.gitt_points(signal, basis["soc"], group, config) for group in gitt]
    parameters = {k: config.policy(k) for k in _PARAMETER_KEYS}
    records: list[dict[str, Any]] = []
    soc = basis["soc"]
    q_abs = signal["q_abs"]
    t = signal["t"]

    def common(**kw: Any) -> dict[str, Any]:
        return dict(
            cell_id=cell_id, cycle_scope="file", provider="BFL",
            provider_version="battery-feature-lab", parameters=parameters,
            interpretation_limits=_LIMITS, **kw,
        )

    # State-of-charge basis.
    records.append(
        _soc_record(
            signal, basis, limits, common, list(basis["reasons"]),
            config.policy("capacity_agreement_fraction"),
        )
    )
    # Pulse blocks.
    for number, block in enumerate(pulses["blocks"]):
        first, last = block[0], block[-1]
        socs = [float(soc[p["start"]]) for p in block if np.isfinite(soc[p["start"]])]
        clusters = len({round(s * 20) for s in socs})
        throughput = float(q_abs[first["start"] - 1])
        segs = signal["segments"]
        records.append(
            make_record(
                record_id=f"operation.pulse_block:{number}",
                record_type="operation.pulse_block",
                source_intervals=[_interval(signal, first["start"], last["end"], "pulse_block")],
                attributes={
                    "block": number,
                    "kind": (
                        "hppc_like"
                        if clusters >= 3
                        and basis["scale"] == "declared_voltage_window"
                        and basis["status"] == "anchored_by_measured_full_charge_and_discharge"
                        and not basis["quality_flags"]
                        else "pulse_set"
                    ),
                    "pulse_count": len(block),
                    "termination_counts": {
                        status: sum(p["termination"] == status for p in block)
                        for status in ("timer", "unknown")
                    },
                    "soc_scale": basis["scale"],
                    "soc_basis_quality_flags": basis["quality_flags"],
                    "directions": sorted({p["direction"] for p in block}),
                    "distinct_durations_s": sorted({round(p["duration_s"], 3) for p in block}),
                    "distinct_current_levels": len({round(abs(p["current_a"]), 3) for p in block}),
                    # Pulses whose current rose to its plateau over their first samples, and the longest rise
                    # (from the step's first sample to its first sample on the plateau).
                    "pulses_with_current_rise": sum(p["rise_samples"] > 0 for p in block),
                    "longest_current_rise_s": max((p["rise_s"] for p in block), default=0.0),
                    "soc_levels_5_percent": clusters,
                    "soc_range": [min(socs), max(socs)] if socs else None,
                    "cycle_index_at_start": segs[first["segment"]]["cycle_start"],
                    "time_s_at_start": float(t[first["start"]]),
                    "cumulative_throughput_ah_at_start": throughput,
                    "equivalent_full_cycles_at_start": (
                        throughput / (2.0 * basis["capacity_discharge_ah"])
                        if (
                            basis["scale"] == "declared_voltage_window"
                            and not basis["quality_flags"] and basis["capacity_discharge_ah"]
                        )
                        else None
                    ),
                    "why_a_pulse_test": (
                        "steps of equal duration repeat, start from rest, hold a constant current (after a rise "
                        "to it over at most half the step), end in a rest, and each moves a small fraction of the "
                        "capacity"
                    ),
                },
                metrics={
                    **_summary("pulse_duration", [p["duration_s"] for p in block], "s"),
                    **_summary("pulse_current", [abs(p["current_a"]) for p in block], "A"),
                    **_summary("rest_before", [p["rest_before_s"] for p in block], "s"),
                    **_summary("rest_after", [p["rest_after_s"] for p in block], "s"),
                },
                method_name="repeated_equal_duration_steps_from_rest",
                **common(),
            )
        )
    if pulses["rejected"]:
        from collections import Counter

        counts = Counter(r for item in pulses["rejected"] for r in item["reasons"])
        records.append(
            make_record(
                record_id="operation.rejected_steps",
                record_type="operation.rejected_steps",
                source_intervals=[],
                attributes={"count": len(pulses["rejected"]), "reasons": dict(sorted(counts.items()))},
                method_name="repeated_equal_duration_steps_from_rest",
                **common(),
            )
        )
    segs = signal["segments"]
    for number, (group, points) in enumerate(zip(gitt, tables)):
        records.append(
            make_record(
                record_id=f"operation.gitt:{number}",
                record_type="operation.gitt",
                source_intervals=[_interval(signal, group[0]["start"], group[-1]["end"], "gitt")],
                attributes={
                    "step_count": len(group),
                    "direction": group[0]["direction"],
                    "cycle_index_at_start": segs[group[0]["segment"]]["cycle_start"],
                },
                metrics={
                    **_summary("step_duration", [g["duration_s"] for g in group], "s"),
                    **_summary("step_current", [abs(g["current_a"]) for g in group], "A"),
                    **_summary("rest_after", [g["rest_after_s"] for g in group], "s"),
                },
                method_name="regular_steps_with_long_rests",
                **common(),
            )
        )
        first, last = segs[group[0]["rest_before"][0]], segs[group[-1]["rest_after"][1]]
        records.append(
            make_record(
                record_id=f"response.gitt_ocv:{number}",
                record_type="response.gitt_ocv",
                source_intervals=[_interval(signal, first["start"], last["end"], "gitt_with_rests")],
                attributes={
                    "gitt_record_id": f"operation.gitt:{number}",
                    "direction": group[0]["direction"],
                    "point_count": len(points),
                    "soc_scale": basis["scale"],
                    "soc_basis_status": basis["status"],
                },
                series={key: [p[key] for p in points] for key in points[0]},
                method_name="last_rest_sample_before_and_after_each_titration_step",
                references=[ts.WEPPNER_HUGGINS, ts.PYPROBE, ts.CELLPY_GITT],
                **{**common(), "interpretation_limits": [_LIMITS[0], *_GITT_LIMITS]},
            )
        )
    for number, run in enumerate(low_rate):
        records.append(
            make_record(
                record_id=f"operation.low_rate_run:{number}",
                record_type="operation.low_rate_run",
                source_intervals=[_interval(signal, run["start"], run["end"], "low_rate_run")],
                attributes={
                    "direction": run["phase"],
                    "cycle_index_at_start": signal["segments"][
                        next(s["number"] for s in signal["segments"] if s["start"] == run["start"])
                    ]["cycle_start"],
                    "c_rate_basis": "nominal capacity supplied by the caller"
                    if config.nominal_capacity_ah
                    else basis["reference_basis"],
                },
                metrics={
                    "c_rate": metric(run["c_rate"], "1/h"),
                    "capacity": metric(run["q_abs_ah"], "A.h"),
                },
                method_name="low_rate_run_over_most_of_the_capacity",
                **common(),
            )
        )
    resistances = _pulse_resistance_records(signal, pulses["blocks"], basis, config, cell_id=cell_id)
    records.extend(resistances)
    summary = _pulse_resistance_summary(resistances, cell_id=cell_id)
    if summary is not None:
        records.append(summary)
    return records


_DCIR_LIMITS = [
    (
        "r_dc_0_1s is the voltage change over the current change 0.1 s after the step began, against the mean of "
        "the rest samples in the last 2 s before the step; it holds every process faster than 0.1 s and the start "
        "of the slower ones."
    ),
    (
        "It is the apparent resistance of the pulse as measured. BFL fits no equivalent circuit: it is not the "
        "ohmic resistance R0 of one, and no RC branch is estimated."
    ),
    (
        "A pulse that follows a short rest after another pulse (the charge pulse of an HPPC pair) starts while the "
        "cell is still relaxing from it; rest_before_s gives that rest."
    ),
]


def _pulse_resistance_records(
    signal: dict[str, Any],
    blocks: list[list[dict[str, Any]]],
    basis: dict[str, Any],
    config: AnalysisConfig,
    *,
    cell_id: str,
) -> list[dict[str, Any]]:
    """One record per accepted pulse: the fixed-time DC resistance at 0.1 s (``pulse_dcir.pulse_checkpoint``),
    or why it cannot be computed. Charge and discharge pulses are each their own record."""

    soc, t, segs = basis["soc"], signal["t"], signal["segments"]
    tolerance = config.policy("dcir_plateau_tolerance")
    parameters = {
        "dcir_time_s": DCIR_TIME_S,
        "rest_baseline_window_s": REST_BASELINE_WINDOW_S,
        "dcir_plateau_tolerance": tolerance,
        "rest_current_threshold_a": config.rest_current_threshold_a,
    }
    basis_flags = list(basis.get("quality_flags") or [])
    if basis["scale"] == "observed_window_only":
        basis_flags.append("soc_basis_cutoffs_not_verified")
    records: list[dict[str, Any]] = []
    for block_number, block in enumerate(blocks):
        for number, pulse in enumerate(block):
            checkpoint, why = pulse_checkpoint(
                signal, pulse, rest_current_threshold_a=config.rest_current_threshold_a,
                plateau_tolerance=tolerance,
            )
            start = pulse["start"]
            attributes: dict[str, Any] = {
                "block": block_number,
                "pulse": number,
                "pulse_block_record_id": f"operation.pulse_block:{block_number}",
                "direction": pulse["direction"],
                # The DCIR source interval includes the preceding rest. Keep the pulse itself addressable.
                "pulse_start_row": segs[pulse["segment"]]["source_interval"]["start_row"],
                "rise_samples": pulse["rise_samples"],
                "rise_s": pulse["rise_s"],
                "current_a": float(pulse["current_a"]),
                "duration_s": float(pulse["duration_s"]),
                "termination": pulse["termination"],
                "rest_before_s": float(pulse["rest_before_s"]),
                "soc_start": float(soc[start]) if np.isfinite(soc[start]) else None,
                "soc_scale": basis["scale"],
                "soc_basis": basis["status"],
                "cycle_index_at_start": segs[pulse["segment"]]["cycle_start"],
                "time_s_at_start": float(t[start]),
            }
            flags = set(basis_flags)
            if pulse["termination"] == "unknown":
                flags.add("pulse_termination_unverified")
            if checkpoint is None:
                value = metric(None, "Ohm", status="not_computable", reason=why)
            else:
                value = metric(checkpoint["value_ohm"], "Ohm")
                attributes["dc_resistance_checkpoint"] = {k: v for k, v in checkpoint.items() if k != "value_ohm"}
                if checkpoint["baseline_rule"] == "last_rest_sample":
                    # no rest sample within the baseline window: the rest's last sample, however long before the step
                    flags.add("rest_baseline_last_sample_only")
            records.append(
                make_record(
                    record_id=f"response.pulse_dc_resistance:{block_number}:{number}",
                    record_type="response.pulse_dc_resistance",
                    cell_id=cell_id,
                    cycle_scope="file",
                    source_intervals=[
                        _interval(signal, segs[pulse["segment"] - 1]["start"], pulse["end"], "rest_and_pulse")
                    ],
                    attributes=attributes,
                    metrics={"r_dc_0_1s": value},
                    provider="BFL",
                    method_name="fixed_time_dc_resistance_at_0_1_s",
                    provider_version="battery-feature-lab",
                    parameters=parameters,
                    references=[HPPC_PAPER, HPPC_REFERENCE],
                    applicability_status="applicable" if checkpoint is not None else "not_computable",
                    applicability_reasons=[] if checkpoint is not None else [why],
                    quality_status="warning" if flags or checkpoint is None else "ok",
                    quality_flags=sorted(flags),
                    interpretation_limits=_DCIR_LIMITS,
                )
            )
    return records


def _pulse_resistance_summary(records: list[dict[str, Any]], *, cell_id: str) -> dict[str, Any] | None:
    """How many pulses have a 0.1 s DC resistance, by direction, and why the others have none."""

    if not records:
        return None
    from collections import Counter

    computed = [r for r in records if r["metrics"]["r_dc_0_1s"]["status"] == "ok"]
    reasons = Counter(r["metrics"]["r_dc_0_1s"]["reason"] for r in records if r not in computed)
    return make_record(
        record_id="response.pulse_dc_resistance_summary",
        record_type="response.pulse_dc_resistance_summary",
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[],
        attributes={
            "direction_counts": dict(sorted(Counter(r["attributes"]["direction"] for r in records).items())),
            "computed_direction_counts": dict(sorted(Counter(r["attributes"]["direction"] for r in computed).items())),
            "rejection_counts_by_reason": dict(sorted(reasons.items())),
            "member_record_ids": [r["record_id"] for r in records],
        },
        metrics={
            "pulse_count": metric(len(records), "1"),
            "computed_count": metric(len(computed), "1"),
        },
        provider="BFL",
        method_name="fixed_time_dc_resistance_at_0_1_s",
        provider_version="battery-feature-lab",
        interpretation_limits=_DCIR_LIMITS[:2],
    )


def _capacity_flags(basis, agreement):
    """Charge and discharge capacities measured between anchors should agree with each other and between
    repeats; when they do not, the capacity (and the state of charge built on it) is a doubtful basis."""

    flags = []
    dis, chg = basis["discharge_capacities_ah"], basis["charge_capacities_ah"]
    if dis and chg:
        a, b = float(np.median(dis)), float(np.median(chg))
        if abs(a - b) > agreement * max(a, b):
            flags.append("charge_and_discharge_capacity_differ")
    for values in (dis, chg):
        if len(values) >= 2 and (max(values) - min(values)) > agreement * max(values):
            flags.append("capacity_differs_between_repeats")
            break
    return flags


def _soc_record(signal, basis, limits, common, reasons, agreement=0.05):
    c_ref = basis["reference_capacity_ah"]
    capacity_flags = _capacity_flags(basis, agreement)
    quality_flags = ([] if limits["basis"] == "declared" else ["cutoff_voltage_not_verified"]) + capacity_flags
    return make_record(
        record_id="operation.soc_basis",
        record_type="operation.soc_basis",
        source_intervals=[
            _interval(signal, a["index"], a["index"] + 1, f"anchor_{int(a['soc'] * 100)}_percent")
            for a in basis["anchors"][:20]
        ],
        attributes={
            "status": basis["status"],
            "soc_scale": basis["scale"],
            "anchors": basis["anchors"],
            "voltage_limits": basis["limits"],
            "reference_capacity_basis": basis["reference_basis"],
            "intervals": [
                {k: v for k, v in iv.items() if k not in {"start_index", "end_index"}}
                for iv in basis["intervals"]
            ],
            "cutoff_confirmation": {
                "declared": "end voltages match the declared cell limits",
                "inferred_from_repeated_run_ends": "end voltages repeat across runs; limits not declared",
                "not_verified": "not verified: the runs do not repeat and no limits were declared",
            }[limits["basis"]],
        },
        metrics={
            "capacity_discharge": _optional(basis["capacity_discharge_ah"], "A.h", "no_full_discharge_between_anchors"),
            "capacity_charge": _optional(basis["capacity_charge_ah"], "A.h", "no_full_charge_between_anchors"),
            "reference_capacity": _optional(c_ref, "A.h", "no_reference_capacity"),
        },
        method_name="measured_full_charge_and_discharge_anchors",
        applicability_status="applicable" if basis["status"] != "not_available" else "not_computable",
        applicability_reasons=reasons,
        quality_status="warning" if quality_flags else "ok",
        quality_flags=quality_flags,
        **common(),
    )


def _optional(value, unit, reason):
    if value is None:
        return metric(None, unit, status="not_computable", reason=reason)
    return metric(value, unit)

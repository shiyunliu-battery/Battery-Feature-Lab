"""Records for the test structure of a whole file: pulse blocks, GITT, low-rate runs, the
state-of-charge basis, open-circuit-voltage sources, the equivalent-circuit fits of pulses, and the
two-window peel of long relaxations."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from battery_feature_lab.analysis import test_structure as ts
from battery_feature_lab.analysis.ecm_fit import analyze_ecm, ecm_summary_record
from battery_feature_lab.analysis.relaxation_peel import analyze_relaxations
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
    ocv = ts.ocv_sources(
        signal, basis["soc"], pulses["blocks"],
        [(group[0]["direction"], points) for group, points in zip(gitt, tables)], low_rate, config,
    )
    choice = ts.choose_ocv(ocv, config.ocv_source)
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
                        "steps of equal duration repeat, start from rest, hold a constant current, "
                        "end in a rest, and each moves a small fraction of the capacity"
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
                },
                metrics={
                    "c_rate": metric(run["c_rate"], "1/h"),
                    "capacity": metric(run["q_abs_ah"], "A.h"),
                },
                method_name="low_rate_run_over_most_of_the_capacity",
                **common(),
            )
        )
    for name, source in ocv.items():
        for branch, points in source["branches"].items():   # one record per branch: never merged
            attributes = {
                "source": name,
                "soc_scale": basis["scale"],
                "used_for_slopes": name == choice,
                "kind": source["kind"],
                "branch": branch,
                "point_count": len(points),
                "interpolated": False,
                "alternatives_present": sorted(set(ocv) - {name}),
            }
            if source.get("selection"):
                attributes["selection"] = source["selection"]
            records.append(
                make_record(
                    record_id=f"response.ocv_source:{name}" + (f":{branch}" if branch else ""),
                    record_type="response.ocv_source",
                    source_intervals=[],
                    attributes=attributes,
                    series={"soc": [p["soc"] for p in points], "voltage_v": [p["voltage_v"] for p in points]},
                    method_name="ocv_from_" + name,
                    **common(),
                )
            )
    ecm = analyze_ecm(
        signal, pulses, basis, ocv, choice, config=config, cell_id=cell_id,
        ocv_slope=ts.ocv_slope_v_per_soc,
    )
    records.extend(ecm)
    summary = ecm_summary_record(ecm, cell_id=cell_id, config=config)
    if summary is not None:
        records.append(summary)
    # Long rests after constant-current steps (HPPC SOC steps, GITT): the two-window peel.
    if config.ecm_fit != "off":
        records.extend(analyze_relaxations(signal, basis, config, cell_id=cell_id))
    return records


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

"""Test structure found from the signal alone.

The module answers four questions about a whole file, without a declared protocol:

1. Which short current steps are a deliberate pulse test, whatever their length, and which are accidents?
2. Which stretches are GITT, low-rate (pseudo-OCV) or full charge and discharge runs?
3. What state-of-charge basis do the measured full charge and discharge give?
4. Which open-circuit-voltage sources does the file hold?

Everything here is deterministic and generic: no cell chemistry, no cycler and no pulse length is assumed.
The thresholds are entries of ``DEFAULT_ANALYSIS_POLICY`` and are written into every record's parameters.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import polars as pl

from battery_feature_lab.analysis.operation import _phase_segments
from battery_feature_lab.analysis.response import _end_drift
from battery_feature_lab.analysis.schema import AnalysisConfig

WEPPNER_HUGGINS = "https://doi.org/10.1149/1.2133112"
PYPROBE = (
    "https://github.com/ImperialCollegeLondon/PyProBE/blob/"
    "755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/analysis/pulsing.py"
)
CELLPY_GITT = (
    "https://github.com/jepegit/cellpy/blob/430a4da7d00a49ce92b203bd95f02bfe5c2866f4/examples/05_GITT.ipynb"
)

ACTIVE = ("charge", "discharge")
TIME_ENDS = {"time", "timer", "time limit", "time_limit", "duration"}
VOLTAGE_ENDS = {"voltage", "voltage limit", "voltage_limit", "voltage cutoff", "voltage_cutoff"}


# ---------------------------------------------------------------------------------------------------
# Signal and segments


def build_signal(frame: pl.DataFrame, config: AnalysisConfig) -> dict[str, Any]:
    """Arrays, cumulative charge and phase segments of a whole file (charge-positive current)."""

    t = frame["test_time_s"].cast(pl.Float64).to_numpy()
    current = frame["current_a"].cast(pl.Float64).to_numpy()
    voltage = frame["voltage_v"].cast(pl.Float64).to_numpy()
    dt = np.diff(t, append=t[-1])
    dt[dt < 0] = 0.0
    finite_dt = dt[dt > 0]
    dt_median = float(np.median(finite_dt)) if finite_dt.size else 0.0
    phase_frame = frame
    # BaSyTec can record its new command before the first loaded sample.
    if {"raw:t-Step[s]", "raw:Command"} <= set(frame.columns) and not (
        {"step_type", "raw:Step Type"} & set(frame.columns)
    ):
        phase_frame = frame.with_columns(pl.col("raw:Command").alias("step_type"))
    phases = _phase_segments(phase_frame, config.rest_current_threshold_a)
    # The current of the last sample of a charge or discharge run is held for the usual sample interval
    # of that run, not across the gap to the next sample: rests are often logged much more slowly than
    # steps (60 s against 10 s), and holding a 1.5 A step current over such a gap adds 25 mAh per step.
    for phase in phases:
        first, end = phase["start"], phase["end"]
        if phase["phase"] in ACTIVE and end - first >= 3:
            usual = dt[first : end - 1]
            usual = usual[usual > 0]
            if usual.size:
                dt[end - 1] = min(dt[end - 1], float(np.median(usual)))
    zoh = np.nan_to_num(current, nan=0.0) * dt
    q_signed = np.cumsum(zoh) / 3600.0
    q_abs = np.cumsum(np.abs(zoh)) / 3600.0
    gap_factor = config.policy("pulse_time_gap_factor")
    records = frame["record_index"].to_numpy() if "record_index" in frame.columns else None
    cycle = (
        frame["cycle_index"].cast(pl.Float64, strict=False).to_numpy()
        if "cycle_index" in frame.columns
        else None
    )
    termination = (
        frame["step_termination_reason"].cast(pl.String, strict=False).to_list()
        if "step_termination_reason" in frame.columns else None
    )
    segments: list[dict[str, Any]] = []
    for number, phase in enumerate(phases):
        i0, i1 = phase["start"], phase["end"]
        last = i1 - 1
        seg_dt = dt[i0:last] if last > i0 else np.array([])
        inner = current[i0 + 1 : last] if i1 - i0 >= 5 else current[i0:i1]
        i_med = float(np.nanmedian(current[i0:i1]))
        plateau = float(np.nanmedian(inner)) if inner.size else i_med
        plateau_cv = (
            float(np.nanstd(inner) / max(abs(plateau), 1e-12)) if inner.size else float("nan")
        )
        before = q_signed[i0 - 1] if i0 > 0 else 0.0
        end_reason = str(termination[last] or "").strip().lower() if termination else ""
        if end_reason in TIME_ENDS:
            end_reason = "timer"
        elif end_reason in VOLTAGE_ENDS:
            end_reason = "voltage_limit"
        else:
            end_reason = "unknown"
        segments.append(
            {
                "number": number,
                "phase": phase["phase"],
                "start": i0,
                "end": i1,
                "duration_s": float(t[last] + dt[last] - t[i0]),
                "termination": end_reason,
                "samples": int(i1 - i0),
                "current_a": plateau,
                "current_cv": plateau_cv,
                "median_current_a": i_med,
                "q_signed_ah": float(q_signed[last] - before),
                "q_abs_ah": float(q_abs[last] - (q_abs[i0 - 1] if i0 > 0 else 0.0)),
                "v_start": float(voltage[i0]),
                "v_end": float(voltage[last]),
                "t_start": float(t[i0]),
                "has_time_gap": bool(
                    seg_dt.size > 1
                    and float(np.median(seg_dt)) > 0
                    and float(np.max(seg_dt)) > gap_factor * float(np.median(seg_dt))
                ),
                "step_index": phase.get("source_step_index"),
                "source_interval": phase["source_interval"],
                "cycle_start": (
                    None
                    if cycle is None or not np.isfinite(cycle[i0])
                    else int(cycle[i0])
                ),
                "record_start": int(records[i0]) if records is not None else None,
            }
        )
    return {
        "t": t,
        "i": current,
        "v": voltage,
        "step_clocks": {
            name: frame[name].cast(pl.Float64, strict=False).to_numpy()
            for name in ("step_time_s", "raw:t-Step[s]")
            if name in frame.columns
        },
        "q_signed": q_signed,
        "q_abs": q_abs,
        "dt_median_s": dt_median,
        "segments": segments,
        "phases": phases,
    }


def merge_runs(signal: dict[str, Any]) -> list[dict[str, Any]]:
    """Contiguous charge (or discharge) segments, such as a CC step and its CV step, as one run."""

    runs: list[dict[str, Any]] = []
    for seg in signal["segments"]:
        if seg["phase"] not in ACTIVE:
            continue
        previous = runs[-1] if runs else None
        if (
            previous is not None
            and previous["phase"] == seg["phase"]
            and previous["last_segment"] == seg["number"] - 1
        ):
            previous["last_segment"] = seg["number"]
            previous["end"] = seg["end"]
            previous["duration_s"] += seg["duration_s"]
            previous["q_signed_ah"] += seg["q_signed_ah"]
            previous["q_abs_ah"] += seg["q_abs_ah"]
            previous["v_end"] = seg["v_end"]
            previous["has_time_gap"] = previous["has_time_gap"] or seg["has_time_gap"]
            continue
        runs.append(
            {
                "phase": seg["phase"],
                "first_segment": seg["number"],
                "last_segment": seg["number"],
                "start": seg["start"],
                "end": seg["end"],
                "t_start": seg["t_start"],
                "duration_s": seg["duration_s"],
                "q_signed_ah": seg["q_signed_ah"],
                "q_abs_ah": seg["q_abs_ah"],
                "v_start": seg["v_start"],
                "v_end": seg["v_end"],
                "has_time_gap": seg["has_time_gap"],
                "first_current_a": seg["current_a"],
            }
        )
    return runs


# ---------------------------------------------------------------------------------------------------
# Voltage limits and the state-of-charge basis


def voltage_limits(
    runs: list[dict[str, Any]],
    declared: tuple[float, float] | None,
    tolerance_v: float,
) -> dict[str, Any]:
    """Cell voltage limits: declared if given, else the end voltage that large runs agree on."""

    if declared is not None:
        low, high = sorted(float(x) for x in declared)
        return {"lower_v": low, "upper_v": high, "basis": "declared", "tolerance_v": tolerance_v}
    eligible = [r for r in runs if not r["has_time_gap"] and np.isfinite(r["v_end"])]
    largest = max((r["q_abs_ah"] for r in eligible), default=0.0)
    big = [r for r in eligible if r["q_abs_ah"] > 0 and r["q_abs_ah"] >= 0.5 * largest]
    upper_ends = sorted(r["v_end"] for r in big if r["phase"] == "charge")
    lower_ends = sorted(r["v_end"] for r in big if r["phase"] == "discharge")
    result: dict[str, Any] = {
        "lower_v": None,
        "upper_v": None,
        "basis": "not_verified",
        "tolerance_v": tolerance_v,
    }
    agreed = 0
    if upper_ends:
        top = upper_ends[-1]
        members = [v for v in upper_ends if top - v <= tolerance_v]
        result["upper_v"] = float(np.median(members))
        agreed += len(members) >= 2
    if lower_ends:
        bottom = lower_ends[0]
        members = [v for v in lower_ends if v - bottom <= tolerance_v]
        result["lower_v"] = float(np.median(members))
        agreed += len(members) >= 2
    if upper_ends and lower_ends and result["upper_v"] <= result["lower_v"]:
        return {"lower_v": None, "upper_v": None, "basis": "not_verified", "tolerance_v": tolerance_v}
    if upper_ends and lower_ends and agreed == 2:
        result["basis"] = "inferred_from_repeated_run_ends"
    return result


def soc_basis(
    signal: dict[str, Any],
    runs: list[dict[str, Any]],
    limits: dict[str, Any],
    nominal_capacity_ah: float | None,
    min_run_fraction: float = 0.5,
) -> dict[str, Any]:
    """Anchor 100 % at the end of a large charge that reached the upper limit and 0 % at the end of a
    large discharge that reached the lower limit; the capacities between anchors are the measured ones."""

    tol = limits["tolerance_v"]
    upper, lower = limits.get("upper_v"), limits.get("lower_v")
    # A full charge or discharge is a large run: a 10 s charge pulse that touches the upper voltage at
    # high state of charge is not one. "Large" is a fraction of the nominal capacity if it is known,
    # else of the largest run in the file.
    largest = max((r["q_abs_ah"] for r in runs), default=0.0)
    size_basis = float(nominal_capacity_ah) if nominal_capacity_ah else largest
    min_run = float(min_run_fraction) * size_basis
    anchors: list[dict[str, Any]] = []
    for run in runs:
        if run["has_time_gap"] or run["q_abs_ah"] < min_run:
            continue
        if run["phase"] == "charge" and upper is not None and run["v_end"] >= upper - tol:
            anchors.append({"soc": 1.0, "index": run["end"] - 1, "run": run})
        elif run["phase"] == "discharge" and lower is not None and run["v_end"] <= lower + tol:
            anchors.append({"soc": 0.0, "index": run["end"] - 1, "run": run})
    q = signal["q_signed"]
    # Consecutive anchors of the same state form a group (a cell fully charged, partly used, fully
    # charged again). A capacity is the net charge between the *nearest* anchors of opposite states:
    # the last of one group and the first of the next.
    groups: list[list[dict[str, Any]]] = []
    for anchor in anchors:
        if groups and groups[-1][0]["soc"] == anchor["soc"]:
            groups[-1].append(anchor)
        else:
            groups.append([anchor])
    kept = [a for group in groups for a in group]
    intervals = []
    for earlier, later in pairwise(groups):
        a, b = earlier[-1], later[0]
        dq = float(q[b["index"]] - q[a["index"]])
        intervals.append(
            {
                "from_soc": a["soc"],
                "to_soc": b["soc"],
                "capacity_ah": abs(dq),
                "direction": "discharge" if a["soc"] > b["soc"] else "charge",
                "start_index": a["index"],
                "end_index": b["index"],
                "sign_consistent": bool((dq < 0) == (a["soc"] > b["soc"])),
            }
        )
    intervals = [x for x in intervals if x["sign_consistent"] and x["capacity_ah"] > 0]
    discharge_caps = [x["capacity_ah"] for x in intervals if x["direction"] == "discharge"]
    charge_caps = [x["capacity_ah"] for x in intervals if x["direction"] == "charge"]
    if discharge_caps:
        reference = float(np.median(discharge_caps))
        reference_basis = "median measured discharge capacity (100 % to 0 %)"
    elif charge_caps:
        reference = float(np.median(charge_caps))
        reference_basis = "median measured charge capacity (0 % to 100 %)"
    elif nominal_capacity_ah:
        reference = float(nominal_capacity_ah)
        reference_basis = "nominal capacity supplied by the caller"
    else:
        # Charge moved in steps (a titration) is larger than any one run: the swing of the net charge is
        # never smaller than the largest run and covers the whole titration.
        swing = float(np.ptp(q)) if q.size else 0.0
        reference = swing if swing > 0 else None
        reference_basis = "largest swing of the net charge in the file (no anchor, no nominal capacity)"
    n = len(q)
    soc = np.full(n, np.nan)
    status = "not_available"
    reasons: list[str] = []
    if limits.get("upper_v") is None or limits.get("lower_v") is None:
        reasons.append("no_voltage_limits")
    if intervals:
        # The end voltage of a run that sets its own limit proves nothing: without declared limits, or
        # end voltages that repeat across large runs, the anchors rest on unverified cutoffs and the
        # status says so.
        status = (
            "anchored_by_measured_full_charge_and_discharge"
            if limits["basis"] == "declared"
            else "anchored_on_unverified_end_voltages"
        )
        if status != "anchored_by_measured_full_charge_and_discharge":
            reasons.append("cutoff_voltage_not_verified")
        for iv in intervals:
            lo, hi = iv["start_index"], iv["end_index"]
            span = q[hi] - q[lo]
            soc[lo : hi + 1] = iv["from_soc"] + (q[lo : hi + 1] - q[lo]) / span * (
                iv["to_soc"] - iv["from_soc"]
            )
        # Inside a group the cell is used between two full charges (or two full discharges): count the
        # charge with the measured capacity and let the next anchor reset the state.
        for group in groups:
            lo, hi = group[0]["index"], group[-1]["index"]
            if hi > lo and reference:
                soc[lo : hi + 1] = group[0]["soc"] + (q[lo : hi + 1] - q[lo]) / reference
                for anchor in group:
                    soc[anchor["index"]] = anchor["soc"]
        first, last = intervals[0], intervals[-1]
        slope_first = (first["to_soc"] - first["from_soc"]) / (
            q[first["end_index"]] - q[first["start_index"]]
        )
        slope_last = (last["to_soc"] - last["from_soc"]) / (
            q[last["end_index"]] - q[last["start_index"]]
        )
        i0, i1 = kept[0]["index"], kept[-1]["index"]
        soc[:i0] = kept[0]["soc"] + (q[:i0] - q[i0]) * slope_first
        soc[i1 + 1 :] = kept[-1]["soc"] + (q[i1 + 1 :] - q[i1]) * slope_last
    elif kept and nominal_capacity_ah:
        status = "single_anchor_with_nominal_capacity"
        anchor = kept[-1]
        soc = anchor["soc"] + (q - q[anchor["index"]]) / nominal_capacity_ah
        reasons.append("capacity_is_the_nominal_one_not_measured")
    elif not kept:
        reasons.append("no_full_charge_to_the_upper_limit_or_full_discharge_to_the_lower_limit")
    else:
        reasons.append("only_one_anchor_and_no_nominal_capacity")
    return {
        "status": status,
        "scale": "declared_voltage_window" if limits["basis"] == "declared" else "observed_window_only",
        "reasons": reasons,
        "anchors": [
            {"soc": a["soc"], "index": a["index"], "time_s": float(signal["t"][a["index"]])}
            for a in kept
        ],
        "intervals": intervals,
        "capacity_discharge_ah": float(np.median(discharge_caps)) if discharge_caps else None,
        "capacity_charge_ah": float(np.median(charge_caps)) if charge_caps else None,
        "discharge_capacities_ah": [float(x) for x in discharge_caps],
        "charge_capacities_ah": [float(x) for x in charge_caps],
        "reference_capacity_ah": reference,
        "reference_basis": reference_basis,
        "soc": soc,
        "limits": limits,
    }


# ---------------------------------------------------------------------------------------------------
# Pulses


def _group_by_duration(items: list[dict[str, Any]], rel_tol: float, dt_factor: float) -> list[list]:
    """Steps whose durations agree within a relative tolerance, or within the sampling interval
    of the steps themselves (a 2 s step sampled every second cannot be timed better than 1 s)."""

    groups: list[list[dict[str, Any]]] = []
    for item in sorted(items, key=lambda x: x["duration_s"]):
        if groups:
            median = float(np.median([x["duration_s"] for x in groups[-1]]))
            local_dt = max(item["dt_s"], float(np.median([x["dt_s"] for x in groups[-1]])))
            if abs(item["duration_s"] - median) <= max(rel_tol * median, dt_factor * local_dt):
                groups[-1].append(item)
                continue
        groups.append([item])
    return groups


def find_pulses(
    signal: dict[str, Any],
    reference_capacity_ah: float | None,
    config: AnalysisConfig,
    *,
    cutoff: dict[str, Any] | None = None,
    gitt_steps: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Pulse candidates, the groups that make them a test, and the blocks of such groups."""

    segs = signal["segments"]
    capacity = reference_capacity_ah
    max_fraction = config.policy("pulse_max_capacity_fraction")
    plateau_cv_max = config.policy("step_plateau_cv_max")
    min_samples = int(config.policy("pulse_min_samples"))
    min_group = int(config.policy("pulse_min_group_size"))
    duration_tol = config.policy("pulse_duration_relative_tolerance")
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, seg in enumerate(segs):
        if seg["phase"] not in ACTIVE or index == 0 or index == len(segs) - 1:
            continue
        if index in gitt_steps:
            continue
        before, after = segs[index - 1], segs[index + 1]
        reasons = []
        termination = seg["termination"]
        if termination == "voltage_limit":
            reasons.append("step_ended_on_voltage_limit")
        elif termination == "unknown" and cutoff and cutoff["basis"] == "declared":
            tol = cutoff["tolerance_v"]
            if (
                (seg["phase"] == "charge" and seg["v_end"] >= cutoff["upper_v"] - tol)
                or (seg["phase"] == "discharge" and seg["v_end"] <= cutoff["lower_v"] + tol)
            ):
                reasons.append("termination_ambiguous_at_declared_voltage_limit")
        if before["phase"] != "rest":
            continue  # a step that does not start from rest is not a pulse candidate at all
        if after["phase"] != "rest":
            reasons.append("not_followed_by_rest")
        if seg["samples"] < min_samples:
            reasons.append("fewer_samples_than_policy")
        if seg["current_a"] * (1 if seg["phase"] == "charge" else -1) <= config.rest_current_threshold_a:
            reasons.append("current_plateau_disagrees_with_pulse_direction")
        if seg["has_time_gap"]:
            reasons.append("time_gap_inside_the_step")
        if not np.isfinite(seg["current_cv"]) or seg["current_cv"] > plateau_cv_max:
            reasons.append("current_not_constant")
        rest_dt = before["duration_s"] / max(before["samples"], 1)
        if before["duration_s"] < max(1.0, 2.0 * rest_dt):
            reasons.append("rest_before_too_short")
        if capacity and seg["q_abs_ah"] / capacity > max_fraction:
            reasons.append("moves_more_charge_than_a_pulse")
        item = {
            "segment": index,
            "direction": seg["phase"],
            "duration_s": seg["duration_s"],
            "current_a": seg["current_a"],
            "q_abs_ah": seg["q_abs_ah"],
            "dt_s": seg["duration_s"] / max(seg["samples"], 1),
            "rest_before_s": before["duration_s"],
            "rest_after_s": after["duration_s"],
            "termination": termination,
            "start": seg["start"],
            "end": seg["end"],
            "reasons": reasons,
        }
        (rejected if reasons else candidates).append(item)
    accepted: list[dict[str, Any]] = []
    for group in _group_by_duration(candidates, duration_tol, 1.5):
        if len(group) >= min_group:
            accepted.extend(group)
        else:
            for item in group:
                item["reasons"].append(f"fewer_than_{min_group}_steps_of_equal_duration")
                rejected.append(item)
    accepted.sort(key=lambda x: x["segment"])
    # Blocks: a run of accepted pulses; more than a fraction of the capacity moved without a pulse
    # (a cycling stretch between two reference tests) starts a new block.
    gap_fraction = config.policy("pulse_block_gap_capacity_fraction")
    blocks: list[list[dict[str, Any]]] = []
    for pulse in accepted:
        if blocks:
            prev = blocks[-1][-1]
            moved = signal["q_abs"][pulse["start"]] - signal["q_abs"][prev["end"] - 1]
            if capacity and moved > gap_fraction * capacity:
                blocks.append([pulse])
                continue
            blocks[-1].append(pulse)
        else:
            blocks.append([pulse])
    return {"accepted": accepted, "rejected": rejected, "blocks": blocks}


# ---------------------------------------------------------------------------------------------------
# GITT and low-rate runs


def find_gitt(
    signal: dict[str, Any],
    reference_capacity_ah: float | None,
    config: AnalysisConfig,
) -> list[list[dict[str, Any]]]:
    """Find consecutive titration-like steps before grouping ordinary pulses."""

    segs = signal["segments"]
    capacity = reference_capacity_ah
    if not capacity:
        return []
    low = config.policy("gitt_step_capacity_fraction_min")
    high = config.policy("gitt_step_capacity_fraction_max")
    rest_ratio = config.policy("gitt_rest_to_step_ratio_min")
    min_group = int(config.policy("gitt_min_steps"))
    min_samples = int(config.policy("pulse_min_samples"))
    pulse_fraction = config.policy("pulse_max_capacity_fraction")
    overlap_rest = config.policy("gitt_overlap_min_rest_to_step_ratio")
    overlap_rate = config.policy("gitt_overlap_max_c_rate")
    plateau_cv = config.policy("step_plateau_cv_max")
    candidates = []
    for index, seg in enumerate(segs[:-1]):
        if seg["phase"] not in ACTIVE or seg["has_time_gap"] or index == 0:
            continue
        # A titration step starts from rest and is a step in its own right: the one-sample step that a
        # cycler logs when a discharge reaches the cutoff voltage is neither.
        before, after = rest_span(segs, index, -1), rest_span(segs, index, 1)
        if before is None or after is None or seg["samples"] < min_samples:
            continue
        if seg["termination"] == "voltage_limit":
            continue
        rest_after_s = sum(s["duration_s"] for s in segs[after[0] : after[1] + 1])
        fraction = seg["q_abs_ah"] / capacity
        if (
            low <= fraction <= high
            and rest_after_s >= rest_ratio * seg["duration_s"]
            and np.isfinite(seg["current_cv"])
            and seg["current_cv"] <= plateau_cv
            and (
                fraction > pulse_fraction
                or (
                    abs(seg["current_a"]) <= overlap_rate * capacity
                    and rest_after_s >= overlap_rest * seg["duration_s"]
                )
            )
        ):
            candidates.append(
                {
                    "segment": index,
                    "direction": seg["phase"],
                    "duration_s": seg["duration_s"],
                    "current_a": seg["current_a"],
                    "q_abs_ah": seg["q_abs_ah"],
                    "dt_s": seg["duration_s"] / max(seg["samples"], 1),
                    "step_index": seg["step_index"],
                    "rest_before": before,
                    "rest_after": after,
                    "rest_after_s": rest_after_s,
                    "start": seg["start"],
                    "end": seg["end"],
                }
            )
    out = []
    for group in _group_by_duration(
        candidates,
        config.policy("pulse_duration_relative_tolerance"),
        1.5,
    ):
        # The steps of one titration follow each other: nothing but rests (and one-sample records)
        # lies between two of them. Steps of the same size that are separated by charging or
        # discharging belong to different tests, such as a pulse repeated in each cycle.
        ordered = sorted(group, key=lambda x: x["segment"])
        chains: list[list[dict[str, Any]]] = []
        for item in ordered:
            previous = chains[-1][-1] if chains else None
            if (
                previous is not None
                and previous["direction"] == item["direction"]
                and np.isclose(previous["current_a"], item["current_a"], rtol=plateau_cv)
                and not _active_between(segs, previous["segment"], item["segment"], min_samples)
            ):
                chains[-1].append(item)
            else:
                chains.append([item])
        out.extend(chain for chain in chains if len(chain) >= min_group)
    return out


def _active_between(segs: list[dict[str, Any]], first: int, second: int, min_samples: int) -> bool:
    """Is there a charge or discharge of more than a few samples between two segments?"""

    return any(
        seg["phase"] in ACTIVE and seg["samples"] >= min_samples for seg in segs[first + 1 : second]
    )


def rest_span(segs: list[dict[str, Any]], index: int, step: int) -> tuple[int, int] | None:
    """The rest next to segment ``index`` (``step`` -1: before it, 1: after it) as its first and last segment.
    A cycler can split one rest into several programme steps (a rest repeated until the voltage settles);
    the cell rests throughout, so the pieces are one rest. None when no rest is adjacent."""

    edge = index + step
    if not 0 <= edge < len(segs) or segs[edge]["phase"] != "rest":
        return None
    far = edge
    while 0 <= far + step < len(segs) and segs[far + step]["phase"] == "rest":
        far += step
    return min(edge, far), max(edge, far)


def _owned(seg: dict[str, Any], step: dict[str, Any] | None) -> bool:
    """A rest-like record that the cycler logged under the step's own programme line."""

    return step is not None and step["step_index"] is not None and seg["step_index"] == step["step_index"]


def gitt_points(
    signal: dict[str, Any], soc: np.ndarray, group: list[dict[str, Any]], config: AnalysisConfig
) -> list[dict[str, Any]]:
    """One open-circuit point per rest of a titration: the rest before step 1 (``after_step`` 0), then the
    rest after each step.

    The voltage is the last sample of the rest, the steady-state voltage of Weppner and Huggins (1977); PyProBE's
    ``pulsing.get_ocv_curve`` and cellpy's GITT example take the same sample. A zero-current record that the
    cycler logs under a step's own programme line belongs to that step, not to the rest. Charge counts from the
    start of step 1, so a point exists without a state-of-charge basis. The voltage slope over the end of the
    rest says whether it had settled; it is not given when the samples in the end window span less than half
    of it (a rest logged every 10 min)."""

    segs, t, v, q = signal["segments"], signal["t"], signal["v"], signal["q_signed"]
    window = config.policy("relaxation_end_window_s")
    min_samples = int(config.policy("relaxation_end_window_min_samples"))
    q0 = q[group[0]["start"] - 1]
    points = []
    for n in range(len(group) + 1):
        previous, following = (group[n - 1] if n else None), (group[n] if n < len(group) else None)
        first, last = previous["rest_after"] if previous else following["rest_before"]
        while first <= last and _owned(segs[first], previous):
            first += 1
        while last >= first and _owned(segs[last], following):
            last -= 1
        if first > last:
            continue
        a, b = segs[first]["start"], segs[last]["end"]
        keep = np.isfinite(t[a:b]) & np.isfinite(v[a:b])
        tt, vv = t[a:b][keep], v[a:b][keep]
        if not tt.size:
            continue
        drift, _, span = _end_drift(tt, vv, window_s=window, min_samples=min_samples)
        points.append(
            {
                "after_step": n,
                "time_s": float(tt[-1]),
                "charge_ah": abs(float(q[b - 1] - q0)),
                "soc": float(soc[b - 1]) if np.isfinite(soc[b - 1]) else None,
                "voltage_v": float(vv[-1]),
                "rest_s": sum(seg["duration_s"] for seg in segs[first : last + 1]),
                "end_drift_v_per_h": drift if span >= 0.5 * window else None,
            }
        )
    return points


def find_low_rate_runs(
    runs: list[dict[str, Any]],
    reference_capacity_ah: float | None,
    config: AnalysisConfig,
) -> list[dict[str, Any]]:
    """Runs that cover most of the capacity at a low rate: pseudo-OCV curves."""

    if not reference_capacity_ah:
        return []
    max_rate = config.policy("low_rate_max_c_rate")
    min_fraction = config.policy("low_rate_min_capacity_fraction")
    out = []
    for run in runs:
        c_rate = abs(run["first_current_a"]) / reference_capacity_ah
        if (
            run["q_abs_ah"] / reference_capacity_ah >= min_fraction
            and c_rate <= max_rate
            and not run["has_time_gap"]
        ):
            out.append({**run, "c_rate": float(c_rate)})
    return out


# ---------------------------------------------------------------------------------------------------
# Open-circuit-voltage sources


def _rest_end_voltage(signal: dict[str, Any], seg: dict[str, Any]) -> float | None:
    """The last finite voltage sample of a rest (see ``gitt_points``)."""

    v = signal["v"][seg["start"] : seg["end"]]
    v = v[np.isfinite(v)]
    return float(v[-1]) if v.size else None   # a rest logged once is still a rest: its last sample


def _measured_samples(s: np.ndarray, v: np.ndarray, step: float = 0.01) -> list[dict[str, Any]]:
    """Measured samples of a low-rate run: its first and last sample and the first sample at or past each
    ``step`` of state of charge between them. Nothing is interpolated: every point is a recorded sample."""

    keep = np.isfinite(s) & np.isfinite(v)
    s, v = s[keep], v[keep]
    if s.size < 2:
        return []
    picks = [0]
    last = s[0]
    for k in range(1, s.size - 1):
        if abs(s[k] - last) >= step:
            picks.append(k)
            last = s[k]
    picks.append(s.size - 1)
    out = [{"soc": float(s[k]), "voltage_v": float(v[k])} for k in picks]
    return sorted(out, key=lambda p: p["soc"])


def ocv_sources(
    signal: dict[str, Any],
    soc: np.ndarray,
    pulse_blocks: list[list[dict[str, Any]]],
    gitt_tables: list[tuple[str, list[dict[str, Any]]]],
    low_rate_runs: list[dict[str, Any]],
    config: AnalysisConfig,
) -> dict[str, dict[str, Any]]:
    """Each open-circuit-voltage source the file holds, as its own table (never merged), with its charge and
    discharge branches kept apart. Every point is measured: a GITT rest end, a recorded low-rate sample or a
    pulse-test rest end. Nothing is interpolated or averaged. ``gitt_tables`` holds each titration's direction
    and its ``gitt_points``; the first titration of each direction is that branch.

    ``{name: {"kind": ..., "branches": {"charge" | "discharge" | None: [points]}}}``; ``None`` is a branch that
    is not stated (pulse-test rests, which follow pulses of both directions)."""

    segs = signal["segments"]
    sources: dict[str, dict[str, Any]] = {}
    branches: dict[str, list[dict[str, Any]]] = {}
    for direction, points in gitt_tables:
        known = [p for p in points if p["soc"] is not None]
        if known and direction not in branches:
            branches[direction] = sorted(
                ({"soc": float(p["soc"]), "voltage_v": float(p["voltage_v"])} for p in known), key=lambda p: p["soc"])
    if branches:
        sources["gitt"] = {"kind": "points", "branches": branches}
    branches = {}
    for run in low_rate_runs:
        if run["phase"] in branches:
            continue
        points = _measured_samples(soc[run["start"] : run["end"]], signal["v"][run["start"] : run["end"]])
        if points:
            branches[run["phase"]] = points
    if branches:
        sources["low_rate"] = {
            "kind": "samples", "branches": branches,
            "c_rates": [float(r["c_rate"]) for r in low_rate_runs],
            "selection": "the run's first and last sample and the first sample past each 1 % of SOC; not interpolated",
        }
    # Pulse tests: the rest voltage before the pulses that follow the longest rests of each block.
    points = []
    for block in pulse_blocks:
        longest = max(p["rest_before_s"] for p in block)
        for pulse in block:
            if pulse["rest_before_s"] >= 0.5 * longest:
                seg = segs[pulse["segment"] - 1]
                v = _rest_end_voltage(signal, seg)
                s = soc[pulse["start"]] if np.isfinite(soc[pulse["start"]]) else None
                if v is not None and s is not None:
                    points.append({"soc": float(s), "voltage_v": v, "rest_s": seg["duration_s"]})
    if points:
        unique: dict[int, dict[str, Any]] = {}
        for p in points:  # one point per 1 % of SOC: the first (pulses of one set share the rest)
            unique.setdefault(round(p["soc"] * 100), p)
        sources["pulse_rest"] = {"kind": "points", "branches": {None: sorted(unique.values(), key=lambda p: p["soc"])}}
    return sources


def choose_ocv(sources: dict[str, dict[str, Any]], preferred: str | None = None) -> str | None:
    """The source used for slopes: the preferred one if the file has it; GITT, then low rate,
    then the pulse-test rests. When only one source exists it is the one."""

    if preferred and preferred in sources:
        return preferred
    for name in ("gitt", "low_rate", "pulse_rest"):
        if name in sources:
            return name
    return None


def branch_points(source: dict[str, Any] | None, direction: str | None) -> list[dict[str, Any]] | None:
    """The points of a source's branch for a pulse of ``direction``: its own branch, else a branch that is not
    stated. The other direction's branch is never used in its place."""

    if not source:
        return None
    branches = source["branches"]
    if direction in branches:
        return branches[direction]
    return branches.get(None)


def ocv_slope_v_per_soc(
    source: dict[str, Any] | None, soc: float, half_width: float = 0.1, direction: str | None = None
) -> float | None:
    """Local slope dOCV/dSOC (V per unit SOC) from the branch of the chosen source for ``direction``, by a
    least-squares line over the points within ``half_width`` of ``soc`` (at least three points)."""

    pts = branch_points(source, direction)
    if not pts or not np.isfinite(soc):
        return None
    s = np.array([p["soc"] for p in pts])
    v = np.array([p["voltage_v"] for p in pts])
    near = np.abs(s - soc) <= half_width
    if near.sum() < 3:
        order = np.argsort(np.abs(s - soc))[:3]
        near = np.zeros_like(near)
        near[order] = True
    if np.unique(s[near]).size < 3 or not s.min() <= soc <= s.max():
        return None
    return float(np.polyfit(s[near], v[near], 1)[0])

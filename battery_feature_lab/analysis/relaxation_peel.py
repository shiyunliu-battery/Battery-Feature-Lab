"""Open-circuit voltage and two RC branches from the long rest after a constant-current step: the two-window peel of
Hentunen, Lehmuspelto and Suomela (2014), https://doi.org/10.1109/TEC.2014.2318205.

Where it applies. The peel needs a rest long enough to hold a late window (240-600 s in the paper) and to end close to
the open-circuit voltage. The paper pulses 10 % of SOC and rests 30 min. Most HPPC tests in Battery Data Commons rest
15-60 s after their 5-30 s pulses, so the peel does not apply to those pulses; the closed-form pulse fit (``ecm_fit``)
stays their method. It applies to the long rests after the SOC steps of an HPPC test (LG HG2: 1.5 A for 230-280 s,
then 69 min), to GITT steps, and to tests built like the paper's. Every constant-current step followed by a rest of at least
``relaxation_peel_min_rest_s`` is read; a short pulse with a long rest is read too, and its slow branch is refused when
the pulse cannot have charged it (``ecm_min_branch_excitation``).

Method, for a step of current ``I`` that ends at ``t0``, and rest samples at ``s = t - t0``:

1. OCV is the last rest sample (the paper's OCV; the steady state of Weppner and Huggins). The drift over the end of
   the rest is reported: a rest that is still moving leaves its last sample short of the OCV.
2. ``u(s) = sign(I) (v(s) - OCV)`` is the overpotential that relaxes, ``sum_k U_k exp(-s / tau_k)``.
3. Slow branch first: a straight line through ``ln u`` over the late window gives ``tau_2`` and ``U_2`` (eqs. 9-10).
   BFL fits every sample of the window, weighted by ``u^2`` so that samples near the noise floor count least; with two
   samples it is the paper's two-point formula.
4. Fast branch: the same over the early window of ``u(s) - U_2 exp(-s / tau_2)`` (eqs. 12-15). The early window needs
   two samples: a rest logged once a minute (LG HG2) has none, and then only the slow branch and the OCV are read.
5. ``R_k = U_k / E(tau_k)`` and ``C_k = tau_k / R_k``, where ``E`` is the current that charged the branch, weighted by
   how much of its charge is left at ``t0``:
   ``E(tau) = (1 / tau) int i(t') exp(-(t0 - t') / tau) dt'`` over the measured current before ``t0``. For a single
   step of duration ``T`` from a relaxed state ``E = I (1 - exp(-T / tau))``, the paper's eq. 22. The integral also
   counts current before the step (an HPPC SOC step starts 40 s after a charge pulse), which eq. 22 leaves out; the
   share it adds is reported as ``history_share``.
6. ``R0 = (u(0-) - U_1 - U_2) / |I|``, from the step's last sample: the overpotential at turn-off less the two branches
   extrapolated to turn-off. It needs both branches and a last step sample close to the turn-off, and it includes
   every process faster than the first rest samples.

Checks (each refuses the branch, with a reason): two samples in the window; a decay inside it; a window spanning at
least ``relaxation_peel_min_window_to_tau_ratio`` of the time constant; the late window starting at least three fast
time constants after turn-off (the paper's own condition) and the time constants at least a factor two apart; the
branch at the start of its window at least ``ecm_min_branch_to_noise_ratio`` times the noise; and the excitation
``E / I`` at least ``ecm_min_branch_excitation``. A refused branch stores no value. The windows are the paper's
defaults; the paper moves the early window to 5-20 s below 10 % SOC, which BFL leaves to the policy.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from battery_feature_lab._version import __version__
from battery_feature_lab.analysis.response import _end_drift
from battery_feature_lab.analysis.schema import AnalysisConfig, make_record, metric
from battery_feature_lab.analysis.test_structure import ACTIVE, rest_span

HENTUNEN_2014 = (
    "Hentunen, Lehmuspelto and Suomela (2014), Time-domain parameter extraction method for Thevenin-equivalent "
    "circuit battery models, IEEE Trans. Energy Convers. 29(3), 558-566, https://doi.org/10.1109/TEC.2014.2318205"
)
METHOD = "two_window_relaxation_peel"
RECORD_TYPE = "response.relaxation_peel"
SUMMARY_TYPE = "response.relaxation_peel_summary"
POLICY_KEYS = (
    "relaxation_peel_min_rest_s",
    "relaxation_peel_fast_window_end_s",
    "relaxation_peel_slow_window_start_s",
    "relaxation_peel_slow_window_end_s",
    "relaxation_peel_min_window_to_tau_ratio",
    "relaxation_peel_r0_max_step_sample_age_s",
    "relaxation_peel_history_share_max",
    "relaxation_peel_end_drift_ratio_max",
    "ecm_min_branch_excitation",
    "ecm_min_branch_to_noise_ratio",
    "step_plateau_cv_max",
    "relaxation_end_window_s",
)
LIMITS = [
    (
        "ocv is the last rest sample. rest_end_drift_v_per_h is the measured drift over the end of the rest and "
        "fitted_end_drift_v_per_h the drift the fitted branches predict there; where the rest moves faster than the "
        "branches say (rest_end_drift_exceeds_fitted_branches), a slower process is still relaxing and the OCV lies "
        "beyond the last sample."
    ),
    (
        "Branch 1 is read from the early window and branch 2 from the late window; a process faster than the first "
        "rest samples is part of R0, and one slower than the rest is part of the OCV."
    ),
    (
        "The values belong to the step's current and SOC: an HPPC SOC step at 0.5C gives the slow branch at 0.5C, "
        "not at the pulse current."
    ),
    "Resistances and capacitances describe the relaxation as measured; they are not physical electrode parameters.",
]


# ---------------------------------------------------------------------------------------------------
# Excitation


def current_holds(signal: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start, end and current of each sample's hold, exactly as the charge counter ``q_signed`` integrates it: a
    sample's current is held until the next sample, except the last sample of a step, whose hold is the step's usual
    interval (a rest logged once a minute does not extend the step)."""

    t, i, q = signal["t"], signal["i"], signal["q_signed"]
    charge_as = np.diff(q, prepend=0.0) * 3600.0
    current = np.nan_to_num(i, nan=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dt = np.where(current != 0, charge_as / current, 0.0)
    dt = np.where(np.isfinite(dt) & (dt > 0), dt, 0.0)
    return t, t + dt, current


def excitation(holds: tuple[np.ndarray, np.ndarray, np.ndarray], t0: float, tau: float) -> float:
    """``E(tau) = (1 / tau) int i(t') exp(-(t0 - t') / tau) dt'`` over the held current before ``t0``: the voltage of an
    RC branch of time constant ``tau`` at ``t0`` is ``R E(tau)``. Exact for a held current; current older than 30 time
    constants (less than 1e-13 of its value is left) is skipped."""

    start, stop, current = holds
    use = (start < t0) & (stop > t0 - 30.0 * tau) & (current != 0)
    end = np.minimum(stop[use], t0)
    return float(np.sum(current[use] * (np.exp(-(t0 - end) / tau) - np.exp(-(t0 - start[use]) / tau))))


# ---------------------------------------------------------------------------------------------------
# Candidates


def find_relaxations(signal: dict[str, Any], config: AnalysisConfig) -> list[dict[str, Any]]:
    """Constant-current steps followed by a rest of at least ``relaxation_peel_min_rest_s`` (pieces of one rest
    joined). The step's duration and charge count contiguous segments of the same direction and current."""

    segs = signal["segments"]
    min_rest = config.policy("relaxation_peel_min_rest_s")
    cv_max = config.policy("step_plateau_cv_max")
    out = []
    for index, seg in enumerate(segs):
        if seg["phase"] not in ACTIVE or seg["samples"] < 2 or seg["has_time_gap"]:
            continue
        if not np.isfinite(seg["current_cv"]) or seg["current_cv"] > cv_max or seg["current_a"] == 0:
            continue
        span = rest_span(segs, index, 1)
        if span is None:
            continue
        rest_s = float(sum(s["duration_s"] for s in segs[span[0] : span[1] + 1]))
        if rest_s < min_rest:
            continue
        first = index
        while (
            first > 0
            and segs[first - 1]["phase"] == seg["phase"]
            and abs(segs[first - 1]["current_a"] - seg["current_a"]) <= cv_max * abs(seg["current_a"])
        ):
            first -= 1
        out.append(
            {
                "step_segment": index,
                "step_first_segment": first,
                "rest_span": span,
                "rest_s": rest_s,
                "direction": seg["phase"],
                "current_a": float(seg["current_a"]),
                "duration_s": float(sum(s["duration_s"] for s in segs[first : index + 1])),
                "charge_ah": float(sum(s["q_signed_ah"] for s in segs[first : index + 1])),
                "t_off": float(seg["t_start"] + seg["duration_s"]),
            }
        )
    return out


# ---------------------------------------------------------------------------------------------------
# Peel


def _line(s: np.ndarray, u: np.ndarray) -> tuple[float, float] | None:
    """``U`` and ``tau`` of ``u = U exp(-s / tau)``: a straight line through ``ln u``, each sample weighted by ``u^2``.
    Through two samples it is the two-point formula of Hentunen et al. (eqs. 9-10)."""

    if s.size < 2 or np.ptp(s) <= 0:
        return None
    w = u**2
    y = np.log(u)
    xm, ym = float(w @ s / w.sum()), float(w @ y / w.sum())
    sxx = float(w @ (s - xm) ** 2)
    slope = float(w @ ((s - xm) * (y - ym)) / sxx) if sxx > 0 else float("nan")
    if not (np.isfinite(slope) and slope < 0):
        return None
    return float(np.exp(ym - slope * xm)), float(-1.0 / slope)


def peel_relaxation(
    candidate: dict[str, Any],
    signal: dict[str, Any],
    holds: tuple[np.ndarray, np.ndarray, np.ndarray],
    config: AnalysisConfig,
) -> dict[str, Any]:
    """The OCV, two branches and R0 of one relaxation, each with its status and reasons."""

    segs = signal["segments"]
    t, v = signal["t"], signal["v"]
    first, last = candidate["rest_span"]
    rows = np.arange(segs[first]["start"], segs[last]["end"])
    rows = rows[np.isfinite(t[rows]) & np.isfinite(v[rows])]
    t0 = candidate["t_off"]
    s = t[rows] - t0
    keep = (s >= 0) & np.r_[True, np.diff(s) > 0]
    rows, s = rows[keep], s[keep]
    out: dict[str, Any] = {"status": {}, "reasons": {}, "first_rest_sample_s": float(s[0]) if s.size else None}
    if s.size < 2:
        out["status"]["ocv"] = "not_computable"
        out["reasons"]["ocv"] = ["fewer_than_two_rest_samples"]
        return out
    y = v[rows]
    ocv = float(y[-1])
    window_s = config.policy("relaxation_end_window_s")
    drift, _, span = _end_drift(
        t[rows], y, window_s=window_s, min_samples=int(config.policy("relaxation_end_window_min_samples"))
    )
    out.update(ocv=ocv, rest_end_drift_v_per_h=drift if span >= 0.5 * window_s else None)
    out["status"]["ocv"], out["reasons"]["ocv"] = "determined", []
    # Noise: the scatter about a straight line over the end of the rest, where the voltage barely moves.
    tail = s >= s[-1] - window_s
    noise = float(np.std(y[tail] - np.polyval(np.polyfit(s[tail], y[tail], 1), s[tail]))) if tail.sum() >= 3 else 0.0
    current = candidate["current_a"]
    sign = 1.0 if current > 0 else -1.0
    u = sign * (y - ocv)
    fast_end = config.policy("relaxation_peel_fast_window_end_s")
    slow_start = config.policy("relaxation_peel_slow_window_start_s")
    slow_end = config.policy("relaxation_peel_slow_window_end_s")
    in_fast = s <= fast_end
    in_slow = (s >= slow_start) & (s <= slow_end)
    out["window_samples"] = {"branch1": int(in_fast.sum()), "branch2": int(in_slow.sum())}
    out["windows_s"] = {"branch1": [0.0, fast_end], "branch2": [slow_start, slow_end]}

    branches: dict[str, dict[str, Any]] = {}
    use2 = in_slow & (u > 0)
    fit2 = _line(s[use2], u[use2]) if use2.sum() >= 2 else None
    if fit2 is None:
        out["status"]["branch2"] = "not_computable"
        out["reasons"]["branch2"] = ["fewer_than_two_samples_in_window" if use2.sum() < 2 else "no_decay_in_window"]
    else:
        branches["branch2"] = {"U": fit2[0], "tau": fit2[1], "used": s[use2]}
    if "branch2" not in branches:
        out["status"]["branch1"] = "not_computable"
        out["reasons"]["branch1"] = ["slow_branch_not_found"]
    else:
        b2 = branches["branch2"]
        u1 = u - b2["U"] * np.exp(-s / b2["tau"])
        use1 = in_fast & (u1 > 0)
        fit1 = _line(s[use1], u1[use1]) if use1.sum() >= 2 else None
        if fit1 is None:
            out["status"]["branch1"] = "not_computable"
            out["reasons"]["branch1"] = [
                "fewer_than_two_samples_in_window" if use1.sum() < 2 else "no_decay_in_window"
            ]
        else:
            branches["branch1"] = {"U": fit1[0], "tau": fit1[1], "used": s[use1]}
    # The residual of the fitted branches over their windows joins the noise estimate.
    used = in_fast | in_slow
    model = sum(b["U"] * np.exp(-s / b["tau"]) for b in branches.values()) if branches else np.zeros_like(s)
    if branches:
        windows = (in_slow if "branch1" not in branches else used) & (u > 0)
        if windows.any():
            noise = max(noise, float(np.sqrt(np.mean((u[windows] - model[windows]) ** 2))))
    out["noise_v"] = noise

    ratio_window = config.policy("relaxation_peel_min_window_to_tau_ratio")
    ratio_noise = config.policy("ecm_min_branch_to_noise_ratio")
    min_excitation = config.policy("ecm_min_branch_excitation")
    duration = candidate["duration_s"]
    out["excitation_fraction"], out["history_share"] = {}, {}
    for name, b in branches.items():
        status, reasons = "determined", []
        tau, amplitude = b["tau"], b["U"]
        e = excitation(holds, t0, tau)
        fraction = e / current
        out["excitation_fraction"][name] = float(fraction)
        single_step = current * (1.0 - np.exp(-duration / tau))
        out["history_share"][name] = float(1.0 - single_step / e) if e != 0 else None
        resistance = amplitude / (sign * e) if e != 0 else float("nan")
        b.update(R=float(resistance), C=float(tau / resistance) if resistance else float("nan"))
        if not (np.isfinite(resistance) and resistance > 0):
            reasons.append("non_physical_sign")
        if not fraction >= min_excitation:
            reasons.append("branch_excitation_below_min")
        if np.ptp(b["used"]) < ratio_window * tau:
            reasons.append("window_shorter_than_tau_fraction")
        if amplitude * np.exp(-b["used"][0] / tau) < ratio_noise * noise:
            reasons.append("branch_below_noise")
        if reasons:
            status = "not_determined"
        out["status"][name], out["reasons"][name] = status, reasons
    if "branch1" in branches:
        tau1, tau2 = branches["branch1"]["tau"], branches["branch2"]["tau"]
        if slow_start < 3.0 * tau1:   # the paper's condition: the fast branch has decayed before the late window
            for name in ("branch1", "branch2"):
                out["status"][name] = "not_determined"
                out["reasons"][name].append("slow_window_starts_before_3_fast_tau")
        if tau2 < 2.0 * tau1:
            for name in ("branch1", "branch2"):
                out["status"][name] = "not_determined"
                out["reasons"][name].append("time_constants_not_separated")
    out["branches"] = {k: {key: b[key] for key in ("U", "tau", "R", "C")} for k, b in branches.items()}
    # Does the end of the rest move as the fitted branches say? A drift they do not explain is a slower process still
    # relaxing (in either direction: an earlier step of the other direction can dominate it), so the last sample is
    # not the OCV. Flagged when the unexplained drift exceeds (ratio - 1) times the fitted one and moves the voltage
    # over the end window by more than the noise criterion, and at least 0.1 mV.
    if branches and out["rest_end_drift_v_per_h"] is not None:
        tail = s >= s[-1] - window_s
        fitted = ocv + sign * sum(b["U"] * np.exp(-s[tail] / b["tau"]) for b in branches.values())
        predicted = float(np.polyfit(s[tail] / 3600.0, fitted, 1)[0]) if tail.sum() >= 2 else None
        out["fitted_end_drift_v_per_h"] = predicted
        measured = out["rest_end_drift_v_per_h"]
        ratio = config.policy("relaxation_peel_end_drift_ratio_max")
        if predicted is not None:
            unexplained = abs(measured - predicted)
            change_v = unexplained * float(np.ptp(s[tail])) / 3600.0
            if unexplained > (ratio - 1.0) * abs(predicted) and change_v >= max(ratio_noise * noise, 1e-4):
                out["slower_process_at_rest_end"] = True

    # R0 at turn-off, from the step's last sample.
    step_seg = segs[candidate["step_segment"]]
    k = step_seg["end"] - 1
    age = float(t0 - t[k])
    out["step_last_sample_age_s"] = age
    reasons = []
    if out["status"].get("branch1") != "determined" or out["status"].get("branch2") != "determined":
        reasons.append("branches_not_determined")
    if not np.isfinite(v[k]):
        reasons.append("nonfinite_step_end_voltage")
    if age > config.policy("relaxation_peel_r0_max_step_sample_age_s"):
        reasons.append("step_last_sample_too_early")
    r0 = float("nan")
    if not reasons:
        # The voltage still moves at the end of the step (the OCV follows the charge): a line through the step's last
        # samples carries the last one to the turn-off.
        tail = np.arange(max(step_seg["start"], k - 4), k + 1)
        tail = tail[np.isfinite(t[tail]) & np.isfinite(v[tail])]
        v_off = float(np.polyval(np.polyfit(t[tail], v[tail], 1), t0)) if tail.size >= 2 else float(v[k])
        u0 = sign * (v_off - ocv)
        r0 = (u0 - branches["branch1"]["U"] - branches["branch2"]["U"]) / abs(current)
        if not (np.isfinite(r0) and r0 > 0):
            reasons.append("non_physical_value")
    out["r0"] = r0
    out["status"]["r0"], out["reasons"]["r0"] = ("determined" if not reasons else "not_determined"), reasons
    if "branch1" not in branches and out["status"].get("branch2") == "determined":
        out["fast_branch_unobserved"] = True
    return out


# ---------------------------------------------------------------------------------------------------
# Records


def _interval(signal: dict[str, Any], first: int, last: int) -> dict[str, Any]:
    segs = signal["segments"]
    a, b = segs[first]["source_interval"], segs[last]["source_interval"]
    return {
        "start_row": int(a["start_row"]),
        "end_row": int(b["end_row"]),
        "start_record": int(a["start_record"]),
        "end_record": int(b["end_record"]),
        "start_time_s": float(a["start_time_s"]),
        "end_time_s": float(b["end_time_s"]),
        "end_sample_time_s": float(b["end_sample_time_s"]),
        "end_time_semantics": b["end_time_semantics"],
        "role": "step_and_relaxation",
    }


def analyze_relaxations(
    signal: dict[str, Any], soc_info: dict[str, Any], config: AnalysisConfig, *, cell_id: str
) -> list[dict[str, Any]]:
    """One ``response.relaxation_peel`` record per long rest after a constant-current step, and a summary."""

    candidates = find_relaxations(signal, config)
    if not candidates:
        return []
    holds = current_holds(signal)
    soc = soc_info["soc"]
    parameters = {key: config.policy(key) for key in POLICY_KEYS}
    records = []
    for number, candidate in enumerate(candidates):
        result = peel_relaxation(candidate, signal, holds, config)
        rest_last = signal["segments"][candidate["rest_span"][1]]
        soc_end = soc[rest_last["end"] - 1]
        status, reasons = result["status"], result["reasons"]
        metrics = {
            "ocv": metric(result.get("ocv"), "V") if status["ocv"] == "determined"
            else metric(None, "V", status="not_computable", reason=";".join(reasons["ocv"])),
        }
        branches = result.get("branches", {})
        for k, name in ((1, "branch1"), (2, "branch2")):
            if status.get(name) == "determined":
                b = branches[name]
                metrics[f"r{k}"], metrics[f"tau{k}"], metrics[f"c{k}"] = (
                    metric(b["R"], "Ohm"), metric(b["tau"], "s"), metric(b["C"], "F")
                )
            else:
                why = ";".join(reasons.get(name, [])) or "not_computed"
                for p, unit in (("r", "Ohm"), ("tau", "s"), ("c", "F")):
                    metrics[f"{p}{k}"] = metric(None, unit, status="not_computable", reason=why)
        if status.get("r0") == "determined":
            metrics["r0"] = metric(result["r0"], "Ohm")
        else:
            metrics["r0"] = metric(None, "Ohm", status="not_computable", reason=";".join(reasons.get("r0", [])) or "not_computed")
        flags = set()
        if result.get("fast_branch_unobserved"):
            flags.add("fast_branch_unobserved")
        if result.get("slower_process_at_rest_end"):
            flags.add("rest_end_drift_exceeds_fitted_branches")
        share_max = config.policy("relaxation_peel_history_share_max")
        if any(
            v is not None and abs(v) > share_max
            for k, v in result.get("history_share", {}).items() if status.get(k) == "determined"
        ):
            flags.add("excitation_includes_earlier_current")
        not_provided = sorted(f"{k}:{r}" for k in ("branch1", "branch2", "r0") for r in reasons.get(k, []))
        determined = sorted(k for k, st in status.items() if st == "determined")
        attributes = {
            "step": {
                "direction": candidate["direction"],
                "current_a": candidate["current_a"],
                "duration_s": candidate["duration_s"],
                "charge_ah": candidate["charge_ah"],
            },
            "soc_after_step": float(soc_end) if np.isfinite(soc_end) else None,
            "soc_scale": soc_info["scale"],
            "rest_s": candidate["rest_s"],
            "rest_pieces": candidate["rest_span"][1] - candidate["rest_span"][0] + 1,
            "first_rest_sample_s": result.get("first_rest_sample_s"),
            "step_last_sample_age_s": result.get("step_last_sample_age_s"),
            "windows_s": result.get("windows_s"),
            "window_samples": result.get("window_samples"),
            "rest_end_drift_v_per_h": result.get("rest_end_drift_v_per_h"),
            "fitted_end_drift_v_per_h": result.get("fitted_end_drift_v_per_h"),
            "noise_mv":result["noise_v"] * 1e3 if result.get("noise_v") is not None else None,
            "excitation_fraction": result.get("excitation_fraction", {}),
            "history_share": result.get("history_share", {}),
            "parameter_status": status,
            "determined": determined,
            "not_provided_reasons": not_provided,
        }
        records.append(
            make_record(
                record_id=f"{RECORD_TYPE}:{number}",
                record_type=RECORD_TYPE,
                cell_id=cell_id,
                cycle_scope="file",
                source_intervals=[_interval(signal, candidate["step_first_segment"], candidate["rest_span"][1])],
                attributes=attributes,
                metrics=metrics,
                provider="BFL",
                method_name=METHOD,
                provider_version=f"battery-feature-lab {__version__}",
                parameters=parameters,
                references=[HENTUNEN_2014],
                applicability_status="applicable" if status["ocv"] == "determined" else "not_computable",
                applicability_reasons=[] if status["ocv"] == "determined" else reasons["ocv"],
                quality_status="warning" if flags or not_provided else "ok",
                quality_flags=sorted(flags | set(not_provided)),
                interpretation_limits=LIMITS,
            )
        )
    records.append(_summary(records, cell_id=cell_id, parameters=parameters))
    return records


def _summary(records: list[dict[str, Any]], *, cell_id: str, parameters: dict[str, Any]) -> dict[str, Any]:
    counts: Counter = Counter()
    reasons: dict[str, Counter] = {"branch1": Counter(), "branch2": Counter(), "r0": Counter()}
    rows = []
    for r in records:
        a, m = r["attributes"], r["metrics"]
        for name in ("ocv", "branch1", "branch2", "r0"):
            counts[f"{name}_determined"] += a["parameter_status"].get(name) == "determined"
        for item in a["not_provided_reasons"]:
            name, why = item.split(":", 1)
            reasons[name][why] += 1
        rows.append(
            {
                "record_id": r["record_id"],
                "direction": a["step"]["direction"],
                "current_a": a["step"]["current_a"],
                "step_s": a["step"]["duration_s"],
                "rest_s": a["rest_s"],
                "soc_after_step": a["soc_after_step"],
                "window_samples": a["window_samples"],
                **{k: m[k]["value"] for k in m if m[k]["value"] is not None},
            }
        )
    return make_record(
        record_id=SUMMARY_TYPE,
        record_type=SUMMARY_TYPE,
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[],
        attributes={
            "relaxations": len(records),
            **{k: int(v) for k, v in sorted(counts.items())},
            "not_provided_reasons": {k: dict(sorted(c.items())) for k, c in reasons.items()},
            "rows": rows,
            "how_to_read": (
                "One row per constant-current step followed by a long rest. branch1 is the early window, branch2 the "
                "late window (Hentunen et al. 2014); a value appears only where its checks pass. A rest logged too "
                "sparsely for the early window gives the OCV and branch2 only."
            ),
        },
        provider="BFL",
        method_name=f"{METHOD}_summary",
        provider_version=f"battery-feature-lab {__version__}",
        parameters=parameters,
        references=[HENTUNEN_2014],
        interpretation_limits=LIMITS,
    )

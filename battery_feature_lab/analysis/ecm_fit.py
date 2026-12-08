"""First- and second-order equivalent-circuit fits of pulse tests.

A *fit unit* is one pulse, or a short chain of pulses separated only by short rests (a discharge and
a charge pulse, say), together with the rests around it. For a single pulse the default uses the
closed-form Thevenin voltage response and recovery from a relaxed state. When supported by the
sampling, a separately calculated 0.1 s DC resistance constrains the loaded response. PyBOP
handles chained units, solver failures and explicit PyBOP requests. A parameter is *provided* only when the data
support it; otherwise the metric is ``not_computable`` and the reason is recorded. No fitted value
of a rejected order is written anywhere.

Policy (all in ``DEFAULT_ANALYSIS_POLICY``, all awaiting domain review):

* determined: the starts that fit equally well agree within a factor, no parameter is at a bound,
  the window is at least twice the time constant, the rest before the unit is at least three time
  constants, and the branch voltage is at least three times the residual;
* an order is provided only if all of its parameters are determined, the fit is good, and (for the
  second order) the residual is lower than the first order's by a set fraction.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import __version__ as scipy_version

from battery_feature_lab.analysis.pulse_ecm import (
    HPPC_REFERENCE,
    fit_pulse_once,
    pulse_checkpoint,
    rectangular_window,
)
from battery_feature_lab.analysis.schema import AnalysisConfig, make_record, metric

R_RANGE = (0.01, 3.0)  # bounds of each resistance, as multiples of the total resistance of the unit


def pybop_available() -> tuple[bool, str | None]:
    try:
        import pybamm  # noqa: F401
        import pybop  # noqa: F401
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - depends on the environment
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def pybop_versions() -> dict[str, str]:
    import pybamm
    import pybop

    return {"pybop": pybop.__version__, "pybamm": pybamm.__version__}


# ---------------------------------------------------------------------------------------------------
# Units


def build_units(signal: dict[str, Any], blocks: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Group the accepted pulses of each block into fit units (see the module docstring)."""

    segs = signal["segments"]
    units: list[dict[str, Any]] = []
    for block_number, block in enumerate(blocks):
        by_segment = {p["segment"]: p for p in block}
        gaps: list[float] = []
        for p in block:
            nxt = by_segment.get(p["segment"] + 2)
            if nxt is not None and segs[p["segment"] + 1]["phase"] == "rest":
                gaps.append(segs[p["segment"] + 1]["duration_s"])
        split = None
        if len(gaps) >= 2:
            ordered = sorted(gaps)
            if ordered[-1] / max(ordered[0], 1e-9) >= 3.0:
                split = float(np.sqrt(ordered[0] * ordered[-1]))
        current: list[dict[str, Any]] = []
        for p in block:
            if current:
                last = current[-1]
                nxt_ok = p["segment"] == last["segment"] + 2 and split is not None
                if nxt_ok and segs[last["segment"] + 1]["duration_s"] < split and len(current) < 4:
                    current.append(p)
                    continue
                units.append({"block": block_number, "pulses": current})
            current = [p]
        if current:
            units.append({"block": block_number, "pulses": current})
    return units


def select_units(units: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """At most ``limit`` units, evenly spread over the file in time order."""

    if len(units) <= limit:
        return units
    picks = np.unique(np.linspace(0, len(units) - 1, limit).round().astype(int))
    return [units[int(i)] for i in picks]


def _unit_window(signal: dict[str, Any], unit: dict[str, Any], post_cap_s: float) -> dict[str, Any] | None:
    segs = signal["segments"]
    first, last = unit["pulses"][0], unit["pulses"][-1]
    start = first["start"] - 1  # the last sample of the rest before: current is (near) zero
    t, i, v = signal["t"], signal["i"], signal["v"]
    after = segs[last["segment"] + 1]
    t_end_limit = t[last["end"] - 1] + min(after["duration_s"], post_cap_s)
    end = int(np.searchsorted(t, t_end_limit, side="right"))
    end = min(end, after["end"])
    tw, iw, vw = t[start:end], i[start:end], v[start:end]
    ok = np.isfinite(tw) & np.isfinite(iw) & np.isfinite(vw)
    tw, iw, vw = tw[ok], iw[ok], vw[ok]
    keep = np.r_[True, np.diff(tw) > 0]  # strictly increasing time (duplicate step-boundary samples)
    tw, iw, vw = tw[keep], iw[keep], vw[keep]
    if tw.size < 10:
        return None
    # Samples taken while the current changes between its rest and plateau values mix two states.
    plateau = max(abs(p["current_a"]) for p in unit["pulses"])
    transition = (np.abs(iw) > 0.05 * plateau) & (
        np.abs(np.abs(iw) - np.array([_nearest_level(x, unit) for x in iw])) > 0.05 * plateau
    )
    transition[0] = False
    tw, iw, vw = tw[~transition], iw[~transition], vw[~transition]
    if tw.size < 10:
        return None
    edges = np.flatnonzero(np.abs(np.diff(iw)) > 0.05 * plateau) + 1
    selected = _thin_indices(tw.size, edges)
    drive = np.union1d(selected, np.r_[edges - 1, edges])
    # Step-hold knots belong only to the current input, never the voltage target.
    hold_t = tw[edges] - np.minimum(1e-3, (tw[edges] - tw[edges - 1]) / 2)
    drive_t = np.r_[tw[drive], hold_t]
    drive_i = np.r_[iw[drive], iw[edges - 1]]
    order = np.argsort(drive_t)
    return {
        "t": tw[selected] - tw[0], "v": vw[selected], "i": iw[selected],
        "t_origin": float(tw[0]),
        "solver_stops": tw[np.union1d(edges, [0, tw.size - 1])] - tw[0],
        "drive_t": drive_t[order] - tw[0], "drive_i": drive_i[order],
        "sample_interval_s": float(np.median(np.diff(tw))),
        "start": start, "end": end,
    }


MAX_WINDOW_POINTS = 500


def _thin_indices(count: int, edges: np.ndarray) -> np.ndarray:
    """Keep voltage samples around significant current edges and thin the rest."""

    if count <= MAX_WINDOW_POINTS:
        return np.arange(count)
    keep = np.zeros(count, dtype=bool)
    keep[0] = keep[-1] = True
    for edge in edges:
        keep[max(edge - 2, 0) : edge + 6] = True
    remaining = max(MAX_WINDOW_POINTS - int(keep.sum()), 0)
    others = np.flatnonzero(~keep)
    if others.size > remaining:
        others = others[np.linspace(0, others.size - 1, remaining).round().astype(int)]
    keep[others] = True
    return np.flatnonzero(keep)


def _nearest_level(value: float, unit: dict[str, Any]) -> float:
    levels = [0.0] + [abs(p["current_a"]) for p in unit["pulses"]]
    return min(levels, key=lambda x: abs(abs(value) - x))


# ---------------------------------------------------------------------------------------------------
# PyBOP


def _make_model_and_values(
    n_rc: int, v0: float, capacity_ah: float, slope_v_per_soc: float, temperature_c: float
):
    import pybamm

    model = pybamm.equivalent_circuit.Thevenin(options={"number of rc elements": n_rc})
    pv = pybamm.ParameterValues("ECM_Example")
    pv.update(
        {
            "Cell capacity [A.h]": capacity_ah,
            "Nominal cell capacity [A.h]": capacity_ah,
            "Initial SoC": 0.5,
            "Open-circuit voltage [V]": lambda soc: v0 + slope_v_per_soc * (soc - 0.5),
            "Entropic change [V/K]": 0.0,
            "Ambient temperature [K]": 273.15 + temperature_c,
            "Initial temperature [K]": 273.15 + temperature_c,
            "Upper voltage cut-off [V]": 1e3,
            "Lower voltage cut-off [V]": -1e3,
            "RCR lookup limit [A]": 1e5,
        },
        check_already_exists=False,
    )
    for k in range(1, n_rc + 1):
        pv.update({f"Element-{k} initial overpotential [V]": 0.0}, check_already_exists=False)
    return model, pv


def _fit_once(
    window: dict[str, Any],
    n_rc: int,
    start: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    capacity_ah: float,
    slope_v_per_soc: float,
    temperature_c: float,
) -> dict[str, float]:
    import pybamm
    import pybop

    model, pv = _make_model_and_values(
        n_rc, float(window["v"][0]), capacity_ah, slope_v_per_soc, temperature_c
    )
    for name, value in start.items():
        lo, hi = bounds[name]
        pv[name] = pybop.Parameter(
            distribution=pybop.LogUniform(lo, hi), initial_value=float(np.clip(value, lo, hi))
        )
    pv["Current function [A]"] = pybamm.Interpolant(
        window["drive_t"], -window["drive_i"], pybamm.t, interpolator="linear"
    )
    dataset = pybop.Dataset({"Time [s]": window["t"], "Voltage [V]": window["v"]})
    # Stop the solver at current edges and interpolate its output at observations.
    # Making every voltage observation a solver stop is much slower on raw data.
    simulator = pybop.pybamm.Simulator(
        model, parameter_values=pv, protocol=(window["solver_stops"], window["t"])
    )
    problem = pybop.Problem(simulator, pybop.RootMeanSquaredError(dataset))
    optimiser = pybop.SciPyMinimize(
        problem, pybop.SciPyMinimizeOptions(method="Nelder-Mead", maxiter=4000)
    )
    result = optimiser.run()
    names = list(problem.parameters.names)  # by name, never by position
    values = dict(zip(names, (float(x) for x in np.atleast_1d(result.x))))
    values["rmse_v"] = float(result.best_cost)
    return values


def _starts(n_rc: int, r_total: float, t_obs: float, count: int) -> list[dict[str, float]]:
    tau_sets_1 = [t_obs / 30, t_obs / 10, t_obs / 4]
    tau_sets_2 = [(t_obs / 40, t_obs / 5), (t_obs / 20, t_obs / 3), (t_obs / 60, t_obs / 8)]
    out = []
    for k in range(count):
        if n_rc == 1:
            tau = tau_sets_1[k % 3]
            r1 = 0.5 * r_total
            out.append({"R0 [Ohm]": 0.5 * r_total, "R1 [Ohm]": r1, "C1 [F]": tau / r1})
        else:
            t1, t2 = tau_sets_2[k % 3]
            r1, r2 = 0.3 * r_total, 0.3 * r_total
            out.append(
                {
                    "R0 [Ohm]": 0.4 * r_total,
                    "R1 [Ohm]": r1,
                    "C1 [F]": t1 / r1,
                    "R2 [Ohm]": r2,
                    "C2 [F]": t2 / r2,
                }
            )
    return out


def _bounds(n_rc: int, r_total: float, dt: float, t_obs: float) -> dict[str, tuple[float, float]]:
    r_lo, r_hi = R_RANGE[0] * r_total, R_RANGE[1] * r_total
    tau_lo, tau_hi = max(2.0 * dt, 1e-3), 5.0 * t_obs
    bounds = {"R0 [Ohm]": (r_lo, r_hi)}
    for k in range(1, n_rc + 1):
        bounds[f"R{k} [Ohm]"] = (r_lo, r_hi)
        bounds[f"C{k} [F]"] = (tau_lo / r_hi, tau_hi / r_lo)
    return bounds


def _near_bound(value: float, bounds: tuple[float, float], margin: float) -> bool:
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    x = np.log(value)
    return bool(x - lo <= margin * (hi - lo) or hi - x <= margin * (hi - lo))


def fit_order(
    window: dict[str, Any],
    n_rc: int,
    *,
    r_total: float,
    dt: float,
    t_obs: float,
    capacity_ah: float,
    slope_v_per_soc: float,
    temperature_c: float,
    rest_before_s: float,
    plateau_current_a: float,
    config: AnalysisConfig,
    fit_once: Callable[..., dict[str, float]] = _fit_once,
) -> dict[str, Any]:
    """Fit one order from several starts and judge every parameter. Returns raw diagnostics."""

    bounds = _bounds(n_rc, r_total, dt, t_obs)
    starts = _starts(n_rc, r_total, t_obs, int(config.policy("ecm_start_count")))
    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for start in starts:
            try:
                fits.append(
                    fit_once(
                        window, n_rc, start, bounds, capacity_ah, slope_v_per_soc, temperature_c
                    )
                )
            except Exception as exc:  # noqa: BLE001  # a failed start is information, not a crash
                fits.append({"error": f"{type(exc).__name__}: {str(exc)[:120]}"})
    good = [f for f in fits if "rmse_v" in f and np.isfinite(f["rmse_v"])]
    if not good:
        return {"n_rc": n_rc, "failed": True, "errors": [f.get("error") for f in fits]}
    best = min(good, key=lambda f: f["rmse_v"])
    agreeing = [f for f in good if f["rmse_v"] <= 1.1 * best["rmse_v"] + 1e-4]

    def branches(f: dict[str, float]) -> list[tuple[float, float]]:
        pairs = [(f[f"R{k} [Ohm]"], f[f"R{k} [Ohm]"] * f[f"C{k} [F]"]) for k in range(1, n_rc + 1)]
        return sorted(pairs, key=lambda p: p[1])  # fast branch first

    best_branches = branches(best)
    agree = True
    factor = config.policy("ecm_start_agreement_factor")
    if len(agreeing) >= 2:
        spreads = []
        stacks = [branches(f) for f in agreeing]
        for k in range(n_rc):
            for col in (0, 1):
                values = np.array([s[k][col] for s in stacks])
                spreads.append(values.max() / values.min())
        spreads.append(
            max(f["R0 [Ohm]"] for f in agreeing) / min(f["R0 [Ohm]"] for f in agreeing)
        )
        agree = bool(max(spreads) <= factor)
    else:
        agree = False  # one start only: nothing to compare with
    margin = config.policy("ecm_bound_margin_fraction")
    tau_bounds = (max(2.0 * dt, 1e-3), 5.0 * t_obs)
    r_bounds = bounds["R0 [Ohm]"]
    rmse = best["rmse_v"]
    status: dict[str, str] = {}
    reasons: dict[str, list[str]] = {}

    r0 = best["R0 [Ohm]"]
    status["R0"] = "determined"
    if _near_bound(r0, r_bounds, margin):
        status["R0"] = "at_bound"
        reasons.setdefault("R0", []).append("at_parameter_bound")
    if not agree:
        status["R0"] = "not_determined" if status["R0"] == "determined" else status["R0"]
        reasons.setdefault("R0", []).append("starts_disagree")
    ratio_rest = config.policy("ecm_min_rest_to_tau_ratio")
    ratio_window = config.policy("ecm_min_window_to_tau_ratio")
    ratio_noise = config.policy("ecm_min_branch_to_noise_ratio")
    for k, (rk, tau) in enumerate(best_branches, start=1):
        name = f"branch{k}"
        status[name] = "determined"
        reasons[name] = []
        if _near_bound(rk, r_bounds, margin) or _near_bound(tau, tau_bounds, margin):
            status[name] = "at_bound"
            reasons[name].append("at_parameter_bound")
        if not agree:
            status[name] = "not_determined" if status[name] == "determined" else status[name]
            reasons[name].append("starts_disagree")
        if t_obs < ratio_window * tau:
            status[name] = "not_determined" if status[name] == "determined" else status[name]
            reasons[name].append("window_shorter_than_2_tau")
        if rest_before_s < ratio_rest * tau:
            status[name] = "not_determined" if status[name] == "determined" else status[name]
            reasons[name].append("rest_before_shorter_than_3_tau")
        if rk * abs(plateau_current_a) < ratio_noise * rmse:
            status[name] = "not_determined" if status[name] == "determined" else status[name]
            reasons[name].append("branch_below_noise")
    return {
        "n_rc": n_rc,
        "failed": False,
        "rmse_v": rmse,
        "r0": r0,
        "branches": best_branches,
        "status": status,
        "reasons": reasons,
        "starts": len(fits),
        "starts_good": len(good),
        "starts_agreeing": len(agreeing),
        "starts_agree": agree,
    }


# ---------------------------------------------------------------------------------------------------
# Records


def analyze_ecm(
    signal: dict[str, Any],
    pulse_structure: dict[str, Any],
    soc_info: dict[str, Any],
    ocv: dict[str, dict[str, Any]],
    ocv_choice: str | None,
    *,
    config: AnalysisConfig,
    cell_id: str,
    ocv_slope,
) -> list[dict[str, Any]]:
    """One record per fit unit and order."""

    base_limits = [
        (
            "The unit is simulated from a relaxed state: a parameter whose time constant is not "
            "much shorter than the rest before the unit is not provided."
        ),
        (
            "Resistances and capacitances describe the pulse as measured; they are not physical "
            "electrode parameters."
        ),
    ]
    if config.ecm_fit == "off":
        return []
    blocks = pulse_structure["blocks"]
    if not blocks:
        return []
    units = build_units(signal, blocks)
    total_units = len(units)
    units = select_units(units, int(config.policy("ecm_max_fits")))
    segs = signal["segments"]
    capacity = soc_info.get("reference_capacity_ah")
    capacity_measured = soc_info.get("status") in (
        "anchored_by_measured_full_charge_and_discharge",
        "anchored_on_unverified_end_voltages",
    )
    soc = soc_info["soc"]
    source = ocv.get(ocv_choice) if ocv_choice else None
    records: list[dict[str, Any]] = []
    pybop_check: tuple[bool, str | None] | None = None
    pybop_version_info: dict[str, str] = {}
    for number, unit in enumerate(units, start=1):
        first, last = unit["pulses"][0], unit["pulses"][-1]
        window = _unit_window(signal, unit, post_cap_s=600.0)
        unit_id = f"u{number:03d}"
        a_int = segs[first["segment"] - 1]["source_interval"]
        b_int = segs[last["segment"] + 1]["source_interval"]
        interval = {
            "start_row": int(a_int["start_row"]),
            "end_row": int(b_int["end_row"]),
            "start_record": int(a_int["start_record"]),
            "end_record": int(b_int["end_record"]),
            "start_time_s": float(a_int["start_time_s"]),
            "end_time_s": float(b_int["end_time_s"]),
            "end_sample_time_s": float(b_int["end_sample_time_s"]),
            "end_time_semantics": b_int["end_time_semantics"],
            "role": "ecm_fit_unit",
        }
        soc_start = float(soc[first["start"]]) if np.isfinite(soc[first["start"]]) else None
        slope = ocv_slope(source, soc_start) if (source and soc_start is not None) else None
        rest_before = float(segs[first["segment"] - 1]["duration_s"])
        pulses = [
            {
                "direction": p["direction"],
                "current_a": float(p["current_a"]),
                "duration_s": float(p["duration_s"]),
                "termination": p["termination"],
            }
            for p in unit["pulses"]
        ]
        dcir = pulse_checkpoint(signal, first, rest_current_threshold_a=config.rest_current_threshold_a)
        try_pulse = config.ecm_fit == "auto" and len(unit["pulses"]) == 1
        versions = {"scipy": scipy_version} if try_pulse else {}
        if window is None:
            for order in (1, 2):
                records.append(
                    _record(
                        cell_id, unit_id, unit, order, interval, pulses, soc_start, None, None,
                        versions, config, base_limits,
                        not_provided=["too_few_finite_samples_in_the_window"],
                        ocv_choice=ocv_choice, capacity=capacity, rest_before=rest_before,
                        total_units=total_units, fitted_units=len(units), soc_info=soc_info,
                        dcir=dcir,
                    )
                )
            continue
        v_pre = float(window["v"][0])
        plateau = max(abs(p["current_a"]) for p in unit["pulses"])
        # Total resistance of the first pulse: voltage change over the pulse divided by its current.
        r_total = abs(float(signal["v"][first["end"] - 1]) - v_pre) / abs(first["current_a"])
        notes: list[str] = []
        usable_slope = slope is not None and capacity is not None and capacity_measured
        if slope is None:
            notes.append("ocv_slope_unknown")
        if capacity is not None and not capacity_measured:
            notes.append("capacity_not_measured")
        temp = _temperature_c(signal, first["start"])
        fit_options = {
            "r_total": max(r_total, 1e-9),
            "capacity_ah": float(capacity or 1.0),
            "slope_v_per_soc": float(slope if usable_slope else 0.0),
            "temperature_c": temp,
            "rest_before_s": rest_before,
            "plateau_current_a": plateau,
            "config": config,
        }
        fits = None
        fit_window = window
        fallback_reason = None
        unavailable: list[str] = []
        if try_pulse:
            fit_window = rectangular_window(signal, first, window, dcir[0])
            fits = {
                order: fit_order(
                    fit_window, order, dt=fit_window["sample_interval_s"],
                    t_obs=float(fit_window["pulse_elapsed_s"][-1]), fit_once=fit_pulse_once,
                    **fit_options,
                )
                for order in (1, 2)
            }
            if all(fit["failed"] for fit in fits.values()):
                fallback_reason = "pulse_optimiser_failed"
        elif config.ecm_fit == "auto":
            fallback_reason = "chained_pulse_unit"

        if fits is None or fallback_reason:
            if pybop_check is None:
                pybop_check = pybop_available()
                if pybop_check[0]:
                    pybop_version_info = pybop_versions()
            if pybop_check[0]:
                versions = pybop_version_info
                fit_window = window
                fits = {
                    order: fit_order(
                        window, order, dt=window["sample_interval_s"],
                        t_obs=float(window["t"][-1]), **fit_options,
                    )
                    for order in (1, 2)
                }
            elif fits is None:
                unavailable.append("pybop_not_importable")
            elif fallback_reason:
                notes.append("pybop_not_importable_for_fallback")
        delta_v = max(abs(float(np.max(window["v"]) - np.min(window["v"]))), 1e-6)
        for order in (1, 2):
            records.append(
                _record(
                    cell_id, unit_id, unit, order, interval, pulses, soc_start, fit_window,
                    fits, versions, config, base_limits, notes=notes, delta_v=delta_v,
                    ocv_choice=ocv_choice, slope=slope if usable_slope else None, capacity=capacity,
                    rest_before=rest_before, total_units=total_units, fitted_units=len(units),
                    soc_info=soc_info, dcir=dcir, fallback_reason=fallback_reason,
                    not_provided=unavailable,
                )
            )
    return records


def _temperature_c(signal: dict[str, Any], index: int) -> float:
    return 25.0  # the thermal sub-model is switched off: resistance is taken as temperature-independent


def _record(
    cell_id, unit_id, unit, order, interval, pulses, soc_start, window, fits, versions, config,
    limits, *, not_provided=None, notes=None, delta_v=None, ocv_choice=None, slope=None,
    capacity=None, rest_before=None, total_units=None, fitted_units=None,
    soc_info=None, dcir=(None, None), fallback_reason=None,
):
    reasons: list[str] = list(not_provided or [])
    metrics: dict[str, dict[str, Any]] = {}
    attributes: dict[str, Any] = {
        "order": order,
        "unit": unit_id,
        "block": unit["block"],
        "pulses": pulses,
        "soc_start": soc_start,
        "ocv_source": ocv_choice,
        "ocv_slope_v_per_soc": slope,
        "reference_capacity_ah": capacity,
        "rest_before_s": rest_before,
        "units_in_file": total_units,
        "units_fitted": fitted_units,
        "notes": list(notes or []),
    }
    measured, dcir_reason = dcir
    metrics["r_dc_0_1s"] = (
        metric(measured["value_ohm"], "Ohm") if measured
        else metric(None, "Ohm", status="not_computable", reason=dcir_reason)
    )
    if measured:
        attributes["dc_resistance_checkpoint"] = {k: v for k, v in measured.items() if k != "value_ohm"}
    if fallback_reason:
        attributes["fallback_reason"] = fallback_reason
    analytic = "scipy" in versions
    if analytic and window is not None:
        for key in ("pulse_clock", "rest_clock"):
            attributes[key] = window[key]
        attributes["dc_resistance_used_as_anchor"] = measured is not None
    names = ["r0"] + [f"{p}{k}" for k in range(1, order + 1) for p in ("r", "tau", "c")]
    units_of = {"r": "Ohm", "tau": "s", "c": "F"}
    provided = False
    if fits is not None:
        fit = fits[order]
        if fit.get("failed"):
            reasons.append("optimiser_failed")
        else:
            attributes.update(
                {
                    "starts": fit["starts"],
                    "starts_agreeing": fit["starts_agreeing"],
                    "rmse_mv": fit["rmse_v"] * 1e3,
                    "relative_rmse": fit["rmse_v"] / delta_v,
                    "parameter_status": fit["status"],
                    "parameter_reasons": fit["reasons"],
                }
            )
            bad = [k for k, s in fit["status"].items() if s != "determined"]
            if "ocv_slope_unknown" in (notes or []) or "capacity_not_measured" in (notes or []):
                # Without a known slope the slow part of the voltage cannot be separated from the OCV.
                bad = [k for k in bad] + [f"branch{j}" for j in range(1, order + 1)]
                reasons.append("ocv_slope_or_capacity_unknown")
            if fit["rmse_v"] / delta_v > config.policy("ecm_relative_rmse_max"):
                reasons.append("poor_fit")
            if order == 2:
                one = fits[1]
                if one.get("failed") is False and fit["rmse_v"] > (
                    1.0 - config.policy("ecm_second_order_rmse_gain_min")
                ) * one["rmse_v"]:
                    reasons.append("no_gain_over_first_order")
            branch_bad = [k for k in bad if k.startswith("branch")]
            for k in branch_bad:
                for why in fit["reasons"].get(k, []):
                    reasons.append(f"{k}:{why}")
            if "R0" in bad:
                reasons.extend(f"R0:{w}" for w in fit["reasons"].get("R0", []))
            provided = not reasons and not bad
            if provided:
                metrics["r0"] = metric(fit["r0"], "Ohm")
                for k, (rk, tau) in enumerate(fit["branches"], start=1):
                    metrics[f"r{k}"] = metric(rk, "Ohm")
                    metrics[f"tau{k}"] = metric(tau, "s")
                    metrics[f"c{k}"] = metric(tau / rk, "F")
            metrics["rmse"] = metric(fit["rmse_v"] * 1e3, "mV")
            metrics["relative_rmse"] = metric(fit["rmse_v"] / delta_v, "1")
    if not provided:
        for name in names:
            if name not in metrics:
                metrics[name] = metric(
                    None, units_of.get(name.rstrip("0123456789"), "Ohm"),
                    status="not_computable", reason="order_not_provided",
                )
    attributes["provided"] = provided
    attributes["not_provided_reasons"] = sorted(set(reasons))
    quality_flags = set(reasons)
    if analytic and window is not None and window["pulse_clock"] == "first_current_sample":
        quality_flags.add("pulse_onset_from_first_current_sample")
    if any(p.get("termination") == "unknown" for p in pulses):
        quality_flags.add("pulse_termination_unverified")
    if soc_info is not None:
        attributes["soc_basis"] = soc_info["status"]
        attributes["soc_scale"] = soc_info["scale"]
        quality_flags.update(soc_info.get("quality_flags", []))
        if soc_info["scale"] == "observed_window_only":
            quality_flags.add("soc_basis_cutoffs_not_verified")
    return make_record(
        record_id=f"response.ecm_fit:{unit_id}:o{order}",
        record_type="response.ecm_fit",
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[interval],
        attributes=attributes,
        metrics=metrics,
        provider="SciPy" if analytic else "PyBOP",
        method_name=(
            f"thevenin_{order}rc_pulse_relaxation_fit" if analytic
            else f"thevenin_{order}rc_pulse_fit"
        ),
        provider_version=(
            versions["scipy"] if analytic
            else f"pybop {versions['pybop']}, pybamm {versions['pybamm']}" if versions
            else "not evaluated"
        ),
        references=[HPPC_REFERENCE],
        parameters={
            k: config.policy(k)
            for k in (
                "ecm_max_fits", "ecm_start_count", "ecm_start_agreement_factor",
                "ecm_bound_margin_fraction", "ecm_min_rest_to_tau_ratio",
                "ecm_min_window_to_tau_ratio", "ecm_min_branch_to_noise_ratio",
                "ecm_second_order_rmse_gain_min", "ecm_relative_rmse_max",
            )
        },
        applicability_status="applicable" if provided else "not_computable",
        applicability_reasons=sorted(set(reasons)),
        quality_status="warning" if quality_flags or not provided else "ok",
        quality_flags=sorted(quality_flags),
        interpretation_limits=limits,
    )


def ecm_summary_record(records: list[dict[str, Any]], *, cell_id: str, config: AnalysisConfig):
    """One compact record over the fit records: how many orders were provided, and why not."""

    from collections import Counter

    fits = [r for r in records if r["record_type"] == "response.ecm_fit" and "order" in r["attributes"]]
    if not fits:
        return None
    rows = []
    reasons: dict[int, Counter] = {1: Counter(), 2: Counter()}
    for r in fits:
        a, m = r["attributes"], r["metrics"]
        order = a["order"]
        reasons[order].update(a["not_provided_reasons"])
        rows.append(
            {
                "unit": a["unit"],
                "block": a["block"],
                "order": order,
                "provided": a["provided"],
                "provider": r["method"]["provider"],
                "soc_start": a["soc_start"],
                "pulses": a["pulses"],
                "rest_before_s": a.get("rest_before_s"),
                "rmse_mv": a.get("rmse_mv"),
                **{k: m[k]["value"] for k in m if k not in {"rmse", "relative_rmse"} and m[k]["value"] is not None},
                "not_provided_reasons": a["not_provided_reasons"],
            }
        )
    counts = {
        f"order{o}_provided": sum(1 for r in fits if r["attributes"]["order"] == o and r["attributes"]["provided"])
        for o in (1, 2)
    }
    totals = {f"order{o}_fitted": sum(1 for r in fits if r["attributes"]["order"] == o) for o in (1, 2)}
    first = fits[0]["attributes"]
    return make_record(
        record_id="response.ecm_summary",
        record_type="response.ecm_summary",
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[],
        attributes={
            **counts,
            **totals,
            "units_in_file": first.get("units_in_file"),
            "units_fitted": first.get("units_fitted"),
            "ocv_source": first.get("ocv_source"),
            "not_provided_reasons_order1": dict(sorted(reasons[1].items())),
            "not_provided_reasons_order2": dict(sorted(reasons[2].items())),
            "fits": rows,
            "how_to_read": (
                "provided=false means the fitted parameters are unavailable. The 0.1 s DC measurement "
                "is evaluated independently. The values of a provided order are effective for the "
                "unit's window and do not describe slower processes than the window shows."
            ),
        },
        provider="BFL",
        method_name="ecm_fit_summary",
        provider_version="battery-feature-lab",
        parameters={},
        interpretation_limits=[
            (
                "First- and second-order values are not comparable with each other: the first "
                "order absorbs the slow branch into one effective branch."
            )
        ],
    )

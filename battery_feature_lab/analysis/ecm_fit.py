"""First- and second-order equivalent-circuit parameters of pulse tests.

A *fit unit* is one pulse, or a short chain of pulses separated only by short rests (a discharge and
a charge pulse, say), together with the rests around it. Only parameters are produced, never a model.

Two methods, in this order:

1. ``relaxation_closed_form`` (the default fit; needs neither PyBOP nor a random start). For a single
   pulse after a rest, interpolate voltage and current at 0.1 s. Record this finite-time DC resistance
   independently. Subtract the identified RC contribution at 0.1 s to estimate the model's effective
   series resistance R0. Where no samples bracket 0.1 s, R0 is anchored instead at the first settled
   sample on the current plateau, whose time after the step began is recorded (``r0_anchor_s``); the
   0.1 s DC resistance then stays unavailable. Each branch is fitted to the relaxation,
   ``v(s) = v_inf + sum_k b_k exp(-s / tau_k)`` with
   ``b_k = I R_k (1 - exp(-T / tau_k))`` for a pulse of duration ``T`` and current ``I``, by variable
   projection (the linear terms solved exactly on a grid of time constants, then refined).
2. ``pybop_thevenin`` (the alternative). Only when the primary fit cannot be applied (a pulse chain,
   no R0 anchor, or inadequate relaxation samples) or the first-order solution fails, the unit is
   simulated from a relaxed state with a Thevenin model (``pybamm.equivalent_circuit.Thevenin``) and
   fitted to the measured voltage with several starts. ``AnalysisConfig.ecm_fit`` can also ask for one
   method only (``closed_form``, ``pybop``). A result that the closed form judges unsupported is not
   sent to PyBOP for a second opinion: the method is fixed by the structure of the unit, not by the
   outcome.

A parameter is *provided* only when the data support it; otherwise the metric is ``not_computable``
and the reason is recorded. No fitted value of a rejected order is written anywhere.

Policy (all in ``DEFAULT_ANALYSIS_POLICY``, all awaiting domain review):

* determined: no parameter is at a bound, the window is at least twice the time constant, the rest
  before the unit is at least three time constants, the branch voltage is at least three times the
  residual, and, for the closed form, the relative standard errors of the branch parameters are
  below a set fraction (for PyBOP, the starts that fit equally well agree within a factor);
* the R0 anchor (0.1 s or the first settled sample) and the sample interval must be short relative to the fastest resolved time
  constant before the effective R0 is provided;
* for the closed form, the circuit must also reproduce the pulse it was read from: the voltage at the end
  of the pulse, within a set fraction of its overpotential. This checks consistency at that point;
  polarization outside the sampled bandwidth can be absorbed by effective R0.
* for the closed form, the pulse must charge each branch to at least a set fraction of its steady-state voltage,
  ``1 - exp(-T / tau_k)`` (``ecm_min_branch_excitation``): below it the branch is an extrapolation by ``1 / (1 -
  exp(-T / tau_k))`` from what the pulse put in;
* an order is provided only if all of its parameters are determined, the fit is good, and (for the
  second order) the residual is lower than the first order's by a set fraction.

A rest that the cycler logged as several programme steps is one rest, before and after the pulse
(``joined_rest``). Where a long rest of the pulse's own direction comes before the pulse, the OCV the relaxation
tends to is known from measured values (``ocv_anchor``), and a provided closed-form order reports the overpotential
that its relaxed voltage leaves unexplained and the resistance it bounds from below (``r_unresolved_min``).

Long rests after constant-current steps (the SOC steps of an HPPC test, GITT) are read by the two-window peel of
``relaxation_peel``, not here.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from battery_feature_lab._version import __version__
from battery_feature_lab.analysis.pulse_dcir import (
    HPPC_REFERENCE,
    first_valid_anchor,
    pulse_checkpoint,
    step_clock,
)
from battery_feature_lab.analysis.response import _end_drift
from battery_feature_lab.analysis.schema import AnalysisConfig, make_record, metric
from battery_feature_lab.analysis.test_structure import ACTIVE, rest_span

R_RANGE = (0.01, 3.0)  # bounds of each resistance, as multiples of the total resistance of the unit


def joined_rest(segs: list[dict[str, Any]], index: int, step: int) -> dict[str, Any] | None:
    """The rest before (``step`` -1) or after (``step`` 1) segment ``index``, with the pieces of a rest that the cycler
    logged as several programme steps joined into one (``rest_span``): LG HG2 HPPC files end the rest after a charge
    pulse with a 5 s step, and the Arbin sodium-ion pulse files split the rest after a charge pulse into 16 s and 119 s.
    ``segment`` is the piece next to ``index`` (its step clock locates the turn-off)."""

    span = rest_span(segs, index, step)
    if span is None:
        return None
    first, last = span
    return {
        "segment": index + step,
        "first_segment": first,
        "last_segment": last,
        "start": segs[first]["start"],
        "end": segs[last]["end"],
        "duration_s": float(sum(s["duration_s"] for s in segs[first : last + 1])),
        "pieces": last - first + 1,
    }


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


def _unit_window(signal: dict[str, Any], unit: dict[str, Any], post_cap_s: float) -> dict[str, Any] | None:
    segs = signal["segments"]
    first, last = unit["pulses"][0], unit["pulses"][-1]
    start = first["start"] - 1  # the last sample of the rest before: current is (near) zero
    t, i, v = signal["t"], signal["i"], signal["v"]
    after = joined_rest(segs, last["segment"], 1) or segs[last["segment"] + 1]
    t_end_limit = t[last["end"] - 1] + min(after["duration_s"], post_cap_s)
    end = int(np.searchsorted(t, t_end_limit, side="right"))
    end = min(end, after["end"])
    tw, iw, vw = t[start:end], i[start:end], v[start:end]
    ok = np.isfinite(tw) & np.isfinite(iw) & np.isfinite(vw)
    tw, iw, vw = tw[ok], iw[ok], vw[ok]
    keep = np.r_[True, np.diff(tw) > 0]  # strictly increasing time (duplicate step-boundary samples)
    tw, iw, vw = tw[keep], iw[keep], vw[keep]
    if tw.size < 6:   # one sample more than the most parameters fitted here (R0, R1, C1, R2, C2)
        return None
    # Samples taken while the current changes between its rest and plateau values mix two states.
    plateau = max(abs(p["current_a"]) for p in unit["pulses"])
    transition = (np.abs(iw) > 0.05 * plateau) & (
        np.abs(np.abs(iw) - np.array([_nearest_level(x, unit) for x in iw])) > 0.05 * plateau
    )
    transition[0] = False
    tw, iw, vw = tw[~transition], iw[~transition], vw[~transition]
    if tw.size < 6:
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
        "t": tw[selected] - tw[0], "v": vw[selected],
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
# Relaxation fit anchored by the fixed 0.1 s DC resistance, or by the first settled sample where no samples bracket 0.1 s

# The checkpoint reasons that only say the samples miss 0.1 s; the first settled sample can anchor R0 then.
NOT_BRACKETED = ("dcir_time_not_bracketed", "dcir_bracket_wider_than_0_2_s")

CLOSED_FORM = "relaxation_closed_form"
PYBOP = "pybop_thevenin"
MAX_RELAXATION_POINTS = 2000


def closed_form_inputs(
    signal: dict[str, Any],
    unit: dict[str, Any],
    post_cap_s: float,
    plateau_tolerance: float,
    anchor: tuple[dict[str, Any] | None, str | None],
) -> tuple[dict[str, Any] | None, str | None]:
    """The R0 anchor and relaxation, or why the default fit cannot run."""

    if len(unit["pulses"]) != 1:
        return None, "multi_pulse_unit"
    checkpoint, anchor_reason = anchor
    if checkpoint is None:
        return None, anchor_reason
    pulse = unit["pulses"][0]
    t, i, v = signal["t"], signal["i"], signal["v"]
    segs = signal["segments"]
    start, end = int(pulse["start"]), int(pulse["end"])
    if start < 1 or end >= t.size:
        return None, "no_rest_around_the_pulse"
    plateau = float(pulse["current_a"])
    if not np.isfinite(plateau) or plateau == 0.0:
        return None, "no_plateau_current"
    inside = np.arange(start, end)
    on_plateau = inside[np.abs(i[inside] - plateau) <= plateau_tolerance * abs(plateau)]
    on_plateau = on_plateau[np.isfinite(t[on_plateau]) & np.isfinite(v[on_plateau])]
    if not on_plateau.size:
        return None, "no_finite_plateau_samples"
    steps = np.diff(t[start:end])
    steps = steps[np.isfinite(steps) & (steps > 0)]
    dt_pulse = float(np.median(steps)) if steps.size else float(signal["dt_median_s"])
    # The turn-off is located by the step clock of the rest piece next to the pulse; the relaxation runs on over
    # every piece of the rest (a rest the cycler split into several steps is one rest).
    after = joined_rest(segs, pulse["segment"], 1)
    if after is None:
        return None, "no_rest_around_the_pulse"
    off_clock = step_clock(signal, end, segs[after["segment"]]["end"])
    t_off = off_clock[2] if off_clock is not None else float(t[start] + pulse["duration_s"])
    duration = t_off - checkpoint["onset_time_s"]
    if duration <= checkpoint["target_s"]:
        return None, "pulse_does_not_extend_past_dcir_checkpoint"
    stop = min(after["end"], int(np.searchsorted(t, t_off + min(after["duration_s"], post_cap_s), side="right")))
    idx = np.arange(end, stop)
    s = t[idx] - t_off
    # Samples taken while the current is still ramping down mix two states and are not relaxation.
    ok = np.isfinite(s) & np.isfinite(v[idx]) & (s >= 0) & (np.abs(i[idx]) <= plateau_tolerance * abs(plateau))
    idx, s = idx[ok], s[ok]
    keep = np.r_[True, np.diff(s) > 0] if s.size else np.array([], dtype=bool)
    idx, s = idx[keep], s[keep]
    # The relaxation must hold more samples than the first-order circuit has parameters (v_inf, b1, tau1); its
    # length against the time constants is checked after the fit (ecm_min_window_to_tau_ratio). A count larger
    # than that minimum would refuse sparsely logged files for their logging rate, not for their data.
    if s.size < 4:
        return None, "too_few_finite_samples_in_the_window"
    y = v[idx]
    if s.size > MAX_RELAXATION_POINTS:  # keep the fast start whole, thin the tail evenly
        head = np.arange(200)
        tail = np.linspace(200, s.size - 1, MAX_RELAXATION_POINTS - 200).round().astype(int)
        pick = np.unique(np.r_[head, tail])
        s, y = s[pick], y[pick]
    k = int(on_plateau[-1])
    return {
        "plateau_a": plateau - checkpoint["baseline_a"],
        "duration_s": duration,
        "checkpoint": checkpoint,
        "turnoff_clock": off_clock[0] if off_clock is not None else "estimated_segment_end",
        "last_on_plateau": {
            "elapsed_s": float(t[k] - checkpoint["onset_time_s"]),
            "v": float(v[k]),
        },
        "dt_pulse_s": dt_pulse,
        "s": s,
        "y": y,
        "dt_relax_s": float(np.median(np.diff(s[:50]))),
        "rest_after_s": after["duration_s"],
        "rest_after_pieces": after["pieces"],
    }, None


def _projected(s: np.ndarray, y: np.ndarray, taus: tuple[float, ...]) -> tuple[np.ndarray, float]:
    """Linear terms (offset and one amplitude per branch) for fixed time constants, and the squared error."""

    basis = np.column_stack([np.ones_like(s)] + [np.exp(-s / tau) for tau in taus])
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    err = y - basis @ coef
    return coef, float(err @ err)


def _fit_relaxation(s: np.ndarray, y: np.ndarray, n_rc: int, tau_bounds: tuple[float, float]):
    from scipy.optimize import least_squares

    lo, hi = tau_bounds
    best: tuple[float, tuple[float, ...], np.ndarray] | None = None
    if n_rc == 1:
        for tau in np.geomspace(lo, hi, 90):
            coef, sse = _projected(s, y, (float(tau),))
            if best is None or sse < best[0]:
                best = (sse, (float(tau),), coef)
    else:
        grid = np.geomspace(lo, hi, 40)
        for a in range(grid.size):
            for b in range(a + 1, grid.size):
                if grid[b] / grid[a] < 2.0:
                    continue
                taus = (float(grid[a]), float(grid[b]))
                coef, sse = _projected(s, y, taus)
                if best is None or sse < best[0]:
                    best = (sse, taus, coef)
    if best is None:
        return None
    _, taus0, coef0 = best
    x0 = [coef0[0]]
    for k in range(n_rc):
        x0 += [coef0[1 + k], taus0[k]]
    x0 = np.array(x0, dtype=float)
    lower = np.array([-np.inf] + [-np.inf, lo] * n_rc)
    upper = np.array([np.inf] + [np.inf, hi] * n_rc)
    x0 = np.clip(x0, lower + 1e-12, upper - 1e-12)

    def residual(x: np.ndarray) -> np.ndarray:
        model = x[0] + sum(x[1 + 2 * k] * np.exp(-s / x[2 + 2 * k]) for k in range(n_rc))
        return model - y

    result = least_squares(residual, x0, bounds=(lower, upper), x_scale="jac", method="trf", max_nfev=400)
    if not result.success:
        raise RuntimeError(f"least_squares did not converge (status {result.status})")
    if not np.all(np.isfinite(result.x)):
        return None
    jac = result.jac
    dof = max(s.size - result.x.size, 1)
    try:
        cov = (2.0 * result.cost / dof) * np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        cov = np.full((result.x.size, result.x.size), np.inf)
    return {
        "x": result.x,
        "cov": cov,
        "rmse_v": float(np.sqrt(np.mean(result.fun**2))),
    }


def fit_closed_form(
    data: dict[str, Any],
    n_rc: int,
    *,
    rest_before_s: float,
    config: AnalysisConfig,
) -> dict[str, Any]:
    """Estimate effective R0 and the relaxation branches of one Thevenin order."""

    s, y = data["s"], data["y"]
    plateau, duration = data["plateau_a"], data["duration_s"]
    t_obs = float(s[-1])
    tau_bounds = (max(2.0 * data["dt_relax_s"], 1e-3), 5.0 * t_obs)
    if tau_bounds[0] >= tau_bounds[1]:
        return {"n_rc": n_rc, "failed": True, "errors": ["window_too_short_for_any_time_constant"]}
    if s.size < 2 * n_rc + 2:   # 1 + 2 n_rc parameters, and one sample more than parameters
        return {"n_rc": n_rc, "failed": True, "errors": ["fewer_relaxation_samples_than_parameters_plus_one"]}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = _fit_relaxation(s, y, n_rc, tau_bounds)
    except Exception as exc:  # noqa: BLE001  # a numerical failure is information, not a crash
        return {"n_rc": n_rc, "failed": True, "errors": [f"{type(exc).__name__}: {str(exc)[:120]}"]}
    if fit is None:
        return {"n_rc": n_rc, "failed": True, "errors": ["no_finite_solution"]}
    x, cov = fit["x"], fit["cov"]
    branches = []
    for k in range(n_rc):
        b, tau = float(x[1 + 2 * k]), float(x[2 + 2 * k])
        branches.append({"k": k, "b": b, "tau": tau, "at": 1 + 2 * k})
    branches.sort(key=lambda item: item["tau"])  # fast branch first
    margin = config.policy("ecm_bound_margin_fraction")
    ratio_rest = config.policy("ecm_min_rest_to_tau_ratio")
    ratio_window = config.policy("ecm_min_window_to_tau_ratio")
    ratio_noise = config.policy("ecm_min_branch_to_noise_ratio")
    max_se = config.policy("ecm_closed_form_max_relative_se")
    min_excitation = config.policy("ecm_min_branch_excitation")
    rmse = fit["rmse_v"]
    status: dict[str, str] = {}
    reasons: dict[str, list[str]] = {}
    parameters: list[tuple[float, float]] = []
    relative_se: dict[str, float | None] = {}
    excitation: dict[str, float | None] = {}

    def worsen(name: str, state: str, why: str) -> None:
        if status[name] == "determined" or (state == "at_bound" and status[name] != "at_bound"):
            status[name] = state
        reasons[name].append(why)

    for number, item in enumerate(branches, start=1):
        name = f"branch{number}"
        status[name] = "determined"
        reasons[name] = []
        b, tau, at = item["b"], item["tau"], item["at"]
        g = 1.0 - np.exp(-duration / tau)
        resistance = b / (plateau * g) if g > 0 else float("nan")
        parameters.append((resistance, tau))
        excitation[name] = float(g) if np.isfinite(g) else None
        if not np.isfinite(resistance) or resistance <= 0:
            worsen(name, "not_determined", "non_physical_sign")
        # The pulse charges the branch to g of its steady-state voltage I R; R = b / (I g) scales any error in b
        # by 1 / g. A 10 s pulse charges a 570 s branch (Hentunen et al. 2014) to 1.7 %: a 0.5 mV error in b is then a
        # 3 mOhm error in R at 9 A. The relative standard error covers noise in this window, not a bias in b (an OCV
        # that is still moving, a current-dependent branch), so the excitation has its own floor.
        if not g >= min_excitation:
            worsen(name, "not_determined", "branch_excitation_below_min")
        if _near_bound(tau, tau_bounds, margin):
            worsen(name, "at_bound", "at_parameter_bound")
        # Relative standard errors by the delta method from the covariance of the fit.
        with np.errstate(all="ignore"):
            var_tau = float(cov[at + 1, at + 1])
            se_tau = np.sqrt(var_tau) / tau if np.isfinite(var_tau) and var_tau >= 0 else np.nan
            se_r = np.nan
            if np.isfinite(resistance) and resistance > 0 and g > 0:
                dg = -(duration / tau**2) * np.exp(-duration / tau)  # d g / d tau
                grad = np.array([1.0 / b, -dg / g])
                block = cov[np.ix_([at, at + 1], [at, at + 1])]
                var_r = float(grad @ block @ grad)
                se_r = np.sqrt(var_r) if np.isfinite(var_r) and var_r >= 0 else np.nan
        # An error that cannot be estimated is stored as null, never as infinity (not valid JSON).
        relative_se[f"r{number}"] = float(se_r) if np.isfinite(se_r) else None
        relative_se[f"tau{number}"] = float(se_tau) if np.isfinite(se_tau) else None
        if not (np.isfinite(se_r) and np.isfinite(se_tau)):
            worsen(name, "not_determined", "parameter_uncertainty_not_estimable")
        elif not (se_r <= max_se and se_tau <= max_se):
            worsen(name, "not_determined", "parameter_uncertainty_large")
        if t_obs < ratio_window * tau:
            worsen(name, "not_determined", "window_shorter_than_2_tau")
        if rest_before_s < ratio_rest * tau:
            worsen(name, "not_determined", "rest_before_shorter_than_3_tau")
        if abs(b) < ratio_noise * rmse:
            worsen(name, "not_determined", "branch_below_noise")
    # The finite-time DC resistance includes polarization from the resolved branches.
    status["R0"], reasons["R0"] = "determined", []
    checkpoint = data["checkpoint"]
    latency = checkpoint["target_s"]
    charged = sum(r * (-np.expm1(-latency / tau)) for r, tau in parameters if np.isfinite(r))
    r0 = checkpoint["value_ohm"] - charged
    if not np.isfinite(r0) or r0 <= 0:
        status["R0"] = "not_determined"
        reasons["R0"].append("non_physical_value")
    fastest = min(tau for _, tau in parameters)
    kind = checkpoint.get("anchor", "dc_resistance_0_1s")
    if latency + data["dt_pulse_s"] > config.policy("ecm_r0_latency_to_tau_max") * fastest:
        status["R0"] = "not_determined"
        reasons["R0"].append(
            "first_valid_sample_not_early_against_resolved_tau" if kind == "first_valid_sample"
            else "dcir_anchor_not_early_against_resolved_tau"
        )
    # Does the circuit reproduce the pulse it was read from? At the last sample on the plateau the
    # measured voltage is the relaxed voltage plus the overpotential of the ohmic step and the branches.
    # This residual checks the pulse prediction but cannot detect every unresolved process.
    end_error = end_fraction = end_observed = None
    last_sample = data["last_on_plateau"]
    if np.isfinite(r0):
        v_inf = float(x[0])
        predicted = r0 * plateau + sum(
            (b / (1.0 - np.exp(-duration / tau))) * (1.0 - np.exp(-last_sample["elapsed_s"] / tau))
            for b, tau in ((float(x[1 + 2 * k]), float(x[2 + 2 * k])) for k in range(n_rc))
        )
        end_observed = float(last_sample["v"] - v_inf)
        end_error = float(end_observed - predicted)
        end_fraction = float(abs(end_error) / max(abs(end_observed), 1e-12))
    return {
        "method": CLOSED_FORM,
        "n_rc": n_rc,
        "failed": False,
        "rmse_v": rmse,
        "pulse_end_observed_v": end_observed,
        "pulse_end_error_v": end_error,
        "pulse_end_error_fraction": end_fraction,
        "r0": r0,
        "r0_anchor": kind,
        "r0_anchor_s": latency,
        "pulse_sample_interval_s": data["dt_pulse_s"],
        "branches": parameters,
        "status": status,
        "reasons": reasons,
        "relative_se": relative_se,
        "excitation": excitation,
        "v_inf": float(x[0]),
        "window_s": t_obs,
    }


def ocv_anchor(
    signal: dict[str, Any],
    pulse: dict[str, Any],
    rest_before: dict[str, Any] | None,
    checkpoint: dict[str, Any],
    slope: float | None,
    capacity_ah: float | None,
    config: AnalysisConfig,
) -> dict[str, Any]:
    """The open-circuit voltage the relaxation after ``pulse`` tends to, from measured values only.

    The voltage at the end of a long rest before the pulse (the R0 baseline) is the OCV there, as Hentunen et al.
    (2014) take the end of a 30 min rest. The pulse moves the SOC by ``dq / capacity``; along the OCV branch of the
    pulse's direction that shifts the OCV by ``slope * dq / capacity``. The capacity cancels: the slope is per unit SOC
    on the same basis, so the shift is ``dOCV/dq * dq`` and a capacity that is not measured is no obstacle. The rest
    must follow a step of the pulse's own direction: after a reversal the cell sits on the other branch of the OCV
    hysteresis, and the pulse moves it back across the gap."""

    segs = signal["segments"]
    out: dict[str, Any] = {"status": "not_computed"}
    if rest_before is None:
        return {**out, "reason": "no_rest_before_the_pulse"}
    out["rest_before_s"] = rest_before["duration_s"]
    if rest_before["duration_s"] < config.policy("ecm_ocv_anchor_min_rest_s"):
        return {**out, "reason": "rest_before_shorter_than_anchor_minimum"}
    previous = next(
        (segs[k] for k in range(rest_before["first_segment"] - 1, -1, -1) if segs[k]["phase"] in ACTIVE), None
    )
    if previous is None:
        return {**out, "reason": "no_step_before_the_rest"}
    if previous["phase"] != pulse["direction"]:
        return {**out, "reason": "direction_reversal_before_the_rest"}
    if slope is None:
        return {**out, "reason": "ocv_slope_unknown"}
    if not capacity_ah:
        return {**out, "reason": "reference_capacity_unknown"}
    q = signal["q_signed"]
    start, end = int(pulse["start"]), int(pulse["end"])
    charge = float(q[end - 1] - (q[start - 1] if start > 0 else 0.0))
    delta_soc = charge / float(capacity_ah)
    t, v = signal["t"], signal["v"]
    rows = np.arange(rest_before["start"], rest_before["end"])
    keep = np.isfinite(t[rows]) & np.isfinite(v[rows])
    drift, _, span = _end_drift(
        t[rows][keep], v[rows][keep],
        window_s=config.policy("relaxation_end_window_s"),
        min_samples=int(config.policy("relaxation_end_window_min_samples")),
    )
    return {
        "status": "computed",
        "rest_before_s": rest_before["duration_s"],
        "rest_end_v": float(checkpoint["baseline_v"]),
        "pulse_charge_ah": charge,
        "delta_soc": delta_soc,
        "ocv_slope_v_per_soc": float(slope),
        "anchor_v": float(checkpoint["baseline_v"] + slope * delta_soc),
        "rest_end_drift_v_per_h": drift if span >= 0.5 * config.policy("relaxation_end_window_s") else None,
    }


# ---------------------------------------------------------------------------------------------------
# PyBOP (the alternative method)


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
                    _fit_once(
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
    """One record per fit unit and order; the method of each unit is recorded with it."""

    mode = config.ecm_fit
    if mode == "off":
        return []
    blocks = pulse_structure["blocks"]
    if not blocks:
        return []
    pybop_state: dict[str, Any] = {}

    def pybop() -> tuple[bool, dict[str, str] | None]:
        """Ask for PyBOP only when a unit needs it: the main method never does."""

        if not pybop_state:
            ok, why = pybop_available()
            pybop_state.update(ok=ok, why=why, versions=pybop_versions() if ok else None)
        return pybop_state["ok"], pybop_state["versions"]

    if mode == "pybop" and not pybop()[0]:
        return [_unavailable_record(cell_id, pybop_state["why"])]
    units = build_units(signal, blocks)
    total_units = len(units)   # every unit is fitted: there is no cap on their number
    segs = signal["segments"]
    capacity = soc_info.get("reference_capacity_ah")
    capacity_measured = soc_info.get("status") in (
        "anchored_by_measured_full_charge_and_discharge",
        "anchored_on_unverified_end_voltages",
    )
    soc = soc_info["soc"]
    source = ocv.get(ocv_choice) if ocv_choice else None
    records: list[dict[str, Any]] = []
    for number, unit in enumerate(units, start=1):
        first, last = unit["pulses"][0], unit["pulses"][-1]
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
        # the OCV slope of the branch of the pulse's own direction (or a branch that is not stated), never the other
        slope = ocv_slope(source, soc_start, direction=first["direction"]) if (source and soc_start is not None) else None
        rest_span_before = joined_rest(segs, first["segment"], -1)
        rest_before = (
            rest_span_before["duration_s"] if rest_span_before is not None
            else float(segs[first["segment"] - 1]["duration_s"])
        )
        pulses = [
            {
                "direction": p["direction"],
                "current_a": float(p["current_a"]),
                "duration_s": float(p["duration_s"]),
                "termination": p["termination"],
            }
            for p in unit["pulses"]
        ]
        common = {
            "cell_id": cell_id, "unit_id": unit_id, "unit": unit, "interval": interval,
            "pulses": pulses, "soc_start": soc_start, "config": config, "ocv_choice": ocv_choice,
            "capacity": capacity, "rest_before": rest_before, "total_units": total_units,
            "fitted_units": len(units), "soc_info": soc_info,
            "dcir": pulse_checkpoint(
                signal,
                first,
                rest_current_threshold_a=config.rest_current_threshold_a,
                plateau_tolerance=config.policy("ecm_plateau_tolerance"),
            ),
        }
        anchor = common["dcir"]
        if anchor[0] is None and anchor[1] in NOT_BRACKETED:
            found, why = first_valid_anchor(
                signal,
                first,
                rest_current_threshold_a=config.rest_current_threshold_a,
                plateau_tolerance=config.policy("ecm_plateau_tolerance"),
                settle_fraction=config.policy("ecm_first_sample_settle_fraction"),
            )
            anchor = (found, None) if found is not None else (None, f"{anchor[1]}; {why}")
        notes: list[str] = []
        usable_slope = slope is not None and capacity is not None and capacity_measured
        if slope is None:
            notes.append("ocv_slope_unknown")
        if capacity is not None and not capacity_measured:
            notes.append("capacity_not_measured")

        # 1. The closed form, where the unit is one pulse that follows a rest.
        method: str | None = None
        fallback_reason: str | None = None
        fits: dict[int, dict[str, Any]] | None = None
        data: dict[str, Any] | None = None
        not_provided: list[str] = []
        if mode in ("auto", "closed_form"):
            data, why = closed_form_inputs(
                signal, unit, 600.0, config.policy("ecm_plateau_tolerance"),
                anchor,
            )
            if data is None:
                if mode == "closed_form":
                    method, not_provided = CLOSED_FORM, [why or "closed_form_not_applicable"]
                else:
                    fallback_reason = why
            else:
                fits = {
                    order: fit_closed_form(data, order, rest_before_s=rest_before, config=config)
                    for order in (1, 2)
                }
                if fits[1].get("failed") and mode == "auto":
                    fallback_reason = "closed_form_failed: " + "; ".join(
                        str(e) for e in fits[1].get("errors", []) if e
                    )
                    fits = None
                else:
                    method = CLOSED_FORM
        else:
            fallback_reason = "pybop_requested"
        if method == CLOSED_FORM:
            if fits is None:  # not applicable and closed form only
                for order in (1, 2):
                    records.append(
                        _record(
                            order=order, fits=None, window=None, method=CLOSED_FORM,
                            fallback_reason=None, not_provided=not_provided, versions=None,
                            **common,
                        )
                    )
                continue
            span = max(float(np.max(data["y"]) - np.min(data["y"])), 1e-6)
            anchor_info = ocv_anchor(
                signal, first, rest_span_before, data["checkpoint"], slope, capacity, config
            )
            for order in (1, 2):
                records.append(
                    _record(
                        order=order, fits=fits, window=None, method=CLOSED_FORM,
                        fallback_reason=None, delta_v=span, notes=notes, versions=None,
                        slope=slope if usable_slope else None, data=data, anchor=anchor_info, **common,
                    )
                )
            continue

        # 2. PyBOP: a chain of pulses, a numerical failure, or an explicit request.
        pybop_ok, versions = pybop()
        if not pybop_ok:
            for order in (1, 2):
                records.append(
                    _record(
                        order=order, fits=None, window=None, method=PYBOP,
                        fallback_reason=fallback_reason, versions=None,
                        not_provided=["pybop_not_importable"], **common,
                    )
                )
            continue
        window = _unit_window(signal, unit, post_cap_s=600.0)
        if window is None:
            for order in (1, 2):
                records.append(
                    _record(
                        order=order, fits=None, window=None, method=PYBOP,
                        fallback_reason=fallback_reason, versions=versions,
                        not_provided=["too_few_finite_samples_in_the_window"], **common,
                    )
                )
            continue
        v_pre = float(window["v"][0])
        plateau = max(abs(p["current_a"]) for p in unit["pulses"])
        # Total resistance of the first pulse: the search scale of the optimiser, not a result.
        r_total = abs(float(signal["v"][first["end"] - 1]) - v_pre) / abs(first["current_a"])
        dt = window["sample_interval_s"]
        t_obs = float(window["t"][-1])
        temp = _temperature_c(signal, first["start"])
        pb_fits: dict[int, dict[str, Any]] = {}
        for order in (1, 2):
            pb_fits[order] = fit_order(
                window,
                order,
                r_total=max(r_total, 1e-9),
                dt=dt,
                t_obs=t_obs,
                capacity_ah=float(capacity or 1.0),
                slope_v_per_soc=float(slope if usable_slope else 0.0),
                temperature_c=temp,
                rest_before_s=rest_before,
                plateau_current_a=plateau,
                config=config,
            )
        delta_v = max(abs(float(np.max(window["v"]) - np.min(window["v"]))), 1e-6)
        for order in (1, 2):
            records.append(
                _record(
                    order=order, fits=pb_fits, window=window, method=PYBOP,
                    fallback_reason=fallback_reason, delta_v=delta_v, notes=notes,
                    versions=versions, slope=slope if usable_slope else None, **common,
                )
            )
    return records


def _unavailable_record(cell_id: str, why: str | None) -> dict[str, Any]:
    return make_record(
        record_id="response.ecm_fit:unavailable",
        record_type="response.ecm_fit",
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[],
        provider="PyBOP",
        method_name="thevenin_pulse_fit",
        provider_version="not installed",
        applicability_status="not_computable",
        applicability_reasons=["pybop_not_importable"],
        quality_status="warning",
        quality_flags=[why or "pybop_not_importable"],
        interpretation_limits=[
            "PyBOP was asked for (ecm_fit=pybop) and cannot be imported; nothing was fitted."
        ],
    )


def _temperature_c(signal: dict[str, Any], index: int) -> float:
    return 25.0  # the thermal sub-model is switched off: resistance is taken as temperature-independent


def _mv(value: float | None) -> float | None:
    return None if value is None else float(value) * 1e3


_CLOSED_FORM_LIMITS = [
    (
        "The branches are read from the relaxation after one pulse that starts from a relaxed state: a "
        "parameter whose time constant is not much shorter than the rest before the pulse, or than "
        "the relaxation window, is not provided."
    ),
    (
        "The effective series resistance R0 is the DC resistance at its anchor (0.1 s, or the first settled "
        "sample where no samples bracket 0.1 s; r0_anchor_s) less the modeled RC contribution at that time. "
        "It can include unresolved faster polarization."
    ),
    "Resistances and capacitances describe the pulse as measured; they are not physical electrode parameters.",
    (
        "A branch is not provided when the pulse charged it to less than ecm_min_branch_excitation of its "
        "steady-state voltage (branch_excitation, 1 - exp(-T / tau)): a 10 s or 18 s pulse cannot identify a branch "
        "of several hundred seconds, whatever the rest after it."
    ),
    (
        "r_unresolved_min is a lower bound on the summed resistance of processes slower than the relaxation "
        "window: the gap between the fitted relaxed voltage and the OCV anchor, over the pulse current. It is "
        "given only where a long rest of the pulse's own direction precedes the pulse (ocv_anchor)."
    ),
]
_PYBOP_LIMITS = [
    (
        "The unit is simulated from a relaxed state: a parameter whose time constant is not "
        "much shorter than the rest before the unit is not provided."
    ),
    (
        "Resistances and capacitances describe the pulse as measured; they are not physical "
        "electrode parameters."
    ),
]
_CLOSED_FORM_POLICY = (
    "ecm_plateau_tolerance", "ecm_first_sample_settle_fraction",
    "ecm_pulse_end_error_max", "ecm_bound_margin_fraction",
    "ecm_min_rest_to_tau_ratio", "ecm_min_window_to_tau_ratio", "ecm_min_branch_to_noise_ratio",
    "ecm_closed_form_max_relative_se", "ecm_r0_latency_to_tau_max",
    "ecm_second_order_rmse_gain_min", "ecm_relative_rmse_max",
    "ecm_min_branch_excitation", "ecm_ocv_anchor_min_rest_s",
)
_PYBOP_POLICY = (
    "ecm_start_count", "ecm_start_agreement_factor",
    "ecm_bound_margin_fraction", "ecm_min_rest_to_tau_ratio",
    "ecm_min_window_to_tau_ratio", "ecm_min_branch_to_noise_ratio",
    "ecm_second_order_rmse_gain_min", "ecm_relative_rmse_max",
)


def _record(
    *, cell_id, unit_id, unit, order, interval, pulses, soc_start, window, fits, versions, config,
    method, fallback_reason, not_provided=None, notes=None, delta_v=None, ocv_choice=None,
    slope=None, capacity=None, rest_before=None, total_units=None, fitted_units=None,
    soc_info=None, data=None, dcir=(None, None), anchor=None,
):
    reasons: list[str] = list(not_provided or [])
    metrics: dict[str, dict[str, Any]] = {}
    quality_extra: set[str] = set()
    closed_form = method == CLOSED_FORM
    attributes: dict[str, Any] = {
        "order": order,
        "unit": unit_id,
        "block": unit["block"],
        "method": method,
        "fallback_reason": fallback_reason,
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
    checkpoint, dcir_reason = dcir
    if checkpoint is None:
        metrics["r_dc_0_1s"] = metric(None, "Ohm", status="not_computable", reason=dcir_reason)
    else:
        metrics["r_dc_0_1s"] = metric(checkpoint["value_ohm"], "Ohm")
        attributes["dc_resistance_checkpoint"] = {
            key: value for key, value in checkpoint.items() if key != "value_ohm"
        }
    if data is not None and data["checkpoint"].get("anchor") == "first_valid_sample":
        # The step at the first settled sample, before the branches' share by then is subtracted.
        attributes["r0_anchor_sample"] = {
            ("uncorrected_ohm" if key == "value_ohm" else key): value
            for key, value in data["checkpoint"].items() if key != "anchor"
        }
    names = ["r0"] + [f"{p}{k}" for k in range(1, order + 1) for p in ("r", "tau", "c")]
    units_of = {"r": "Ohm", "tau": "s", "c": "F"}
    provided = False
    if fits is not None:
        fit = fits[order]
        if fit.get("failed"):
            reasons.append("optimiser_failed")
            if fit.get("errors"):
                attributes["errors"] = [str(e) for e in fit["errors"] if e][:3]
        else:
            attributes.update(
                {
                    "rmse_mv": fit["rmse_v"] * 1e3,
                    "relative_rmse": fit["rmse_v"] / delta_v,
                    "parameter_status": fit["status"],
                    "parameter_reasons": fit["reasons"],
                }
            )
            if closed_form:
                attributes.update(
                    {
                        "relaxation_window_s": fit["window_s"],
                        "rest_after_s": data["rest_after_s"],
                        "rest_after_pieces": data["rest_after_pieces"],
                        "branch_excitation": fit["excitation"],
                        "r0_anchor": fit["r0_anchor"],
                        "r0_anchor_s": fit["r0_anchor_s"],
                        "pulse_sample_interval_s": fit["pulse_sample_interval_s"],
                        "turnoff_clock": data["turnoff_clock"],
                        "relative_standard_error": fit["relative_se"],
                        "pulse_end_observed_mv": _mv(fit["pulse_end_observed_v"]),
                        "pulse_end_error_mv": _mv(fit["pulse_end_error_v"]),
                        "pulse_end_error_fraction": fit["pulse_end_error_fraction"],
                    }
                )
            else:
                attributes.update(
                    {"starts": fit["starts"], "starts_agreeing": fit["starts_agreeing"]}
                )
            bad = [k for k, st in fit["status"].items() if st != "determined"]
            if not closed_form and (
                "ocv_slope_unknown" in (notes or []) or "capacity_not_measured" in (notes or [])
            ):
                # Without a known slope the slow part of the voltage cannot be separated from the OCV.
                bad = [k for k in bad] + [f"branch{j}" for j in range(1, order + 1)]
                reasons.append("ocv_slope_or_capacity_unknown")
            if fit["rmse_v"] / delta_v > config.policy("ecm_relative_rmse_max"):
                reasons.append("poor_fit")
            end_fraction = fit.get("pulse_end_error_fraction")
            if closed_form and end_fraction is not None and end_fraction > config.policy(
                "ecm_pulse_end_error_max"
            ):
                reasons.append("pulse_end_not_reproduced")
            if order == 2:
                one = fits[1]
                if one.get("failed") is False and fit["rmse_v"] > (
                    1.0 - config.policy("ecm_second_order_rmse_gain_min")
                ) * one["rmse_v"]:
                    reasons.append("no_gain_over_first_order")
            for k in (k for k in bad if k.startswith("branch")):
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
                if closed_form:
                    _unresolved(metrics, attributes, quality_extra, fit, data, anchor, config)
            metrics["rmse"] = metric(fit["rmse_v"] * 1e3, "mV")
            metrics["relative_rmse"] = metric(fit["rmse_v"] / delta_v, "1")
    if not provided:
        for name in names:
            if name not in metrics:
                metrics[name] = metric(
                    None, units_of.get(name.rstrip("0123456789"), "Ohm"),
                    status="not_computable", reason="order_not_provided",
                )
    if closed_form:
        if anchor is not None:
            attributes["ocv_anchor"] = anchor
        if "r_unresolved_min" not in metrics:
            why = "order_not_provided" if not provided else f"ocv_anchor_{(anchor or {}).get('reason', 'not_computed')}"
            metrics["r_unresolved_min"] = metric(None, "Ohm", status="not_computable", reason=why)
    attributes["provided"] = provided
    attributes["not_provided_reasons"] = sorted(set(reasons))
    quality_flags = set(reasons) | quality_extra
    anchors = [checkpoint] + ([data["checkpoint"]] if data is not None else [])
    if any(a is not None and a.get("baseline_rule") == "last_rest_sample" for a in anchors):
        # no rest sample within the baseline window: the rest's last sample, however long before the step
        quality_flags.add("rest_baseline_last_sample_only")
    if any(p.get("termination") == "unknown" for p in pulses):
        quality_flags.add("pulse_termination_unverified")
    if soc_info is not None:
        attributes["soc_basis"] = soc_info["status"]
        attributes["soc_scale"] = soc_info["scale"]
        quality_flags.update(soc_info.get("quality_flags", []))
        if soc_info["scale"] == "observed_window_only":
            quality_flags.add("soc_basis_cutoffs_not_verified")
    if closed_form:
        provider, version = "BFL", f"battery-feature-lab {__version__}"
        method_name = f"relaxation_closed_form_{order}rc"
        policy_keys, limits = _CLOSED_FORM_POLICY, _CLOSED_FORM_LIMITS
        references = [
            "Thevenin equivalent circuit: v(t) = OCV + I R0 + sum_k I R_k (1 - exp(-t / tau_k)) under a current step I",
        ]
    else:
        provider = "PyBOP"
        version = f"pybop {versions['pybop']}, pybamm {versions['pybamm']}" if versions else "not installed"
        method_name = f"thevenin_{order}rc_pulse_fit"
        policy_keys, limits = _PYBOP_POLICY, _PYBOP_LIMITS
        references = []
    if checkpoint is not None:
        references.append(HPPC_REFERENCE)
    return make_record(
        record_id=f"response.ecm_fit:{unit_id}:o{order}",
        record_type="response.ecm_fit",
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[interval],
        attributes=attributes,
        metrics=metrics,
        provider=provider,
        method_name=method_name,
        provider_version=version,
        parameters={k: config.policy(k) for k in policy_keys},
        references=references,
        applicability_status="applicable" if provided else "not_computable",
        applicability_reasons=sorted(set(reasons)),
        quality_status="warning" if quality_flags or not provided else "ok",
        quality_flags=sorted(quality_flags),
        interpretation_limits=limits,
    )


def _unresolved(metrics, attributes, quality_extra, fit, data, anchor, config) -> None:
    """The overpotential still unrelaxed at the end of the window, against the OCV anchor, for a provided order.

    The fit's relaxed voltage ``v_inf`` is where the resolved branches decay to. A process slower than the window
    is still polarized there, so the cell's OCV lies beyond ``v_inf``. For such a process of resistance R_s and time
    constant tau_s, the remaining voltage is ``I R_s (1 - exp(-T / tau_s)) exp(-s / tau_s)`` with both factors at most
    one, so ``(v_inf - anchor) / I`` is a lower bound on R_s (summed over all slow processes), whatever tau_s is."""

    if not anchor or anchor.get("status") != "computed":
        return
    plateau = data["plateau_a"]
    gap = fit["v_inf"] - anchor["anchor_v"]
    attributes["unresolved_overpotential_mv"] = gap * 1e3
    bound = gap / plateau
    noise = config.policy("ecm_min_branch_to_noise_ratio") * fit["rmse_v"]
    if not np.isfinite(bound) or bound <= 0:
        metrics["r_unresolved_min"] = metric(None, "Ohm", status="not_computable", reason="anchor_not_beyond_relaxed_voltage")
    elif abs(gap) < noise:
        metrics["r_unresolved_min"] = metric(None, "Ohm", status="not_computable", reason="unresolved_overpotential_below_noise")
    else:
        metrics["r_unresolved_min"] = metric(bound, "Ohm")
        quality_extra.add("relaxation_incomplete_in_window")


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
                "method": a.get("method"),
                "fallback_reason": a.get("fallback_reason"),
                "order": order,
                "provided": a["provided"],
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
    methods = {
        m: len({r["attributes"]["unit"] for r in fits if r["attributes"].get("method") == m})
        for m in (CLOSED_FORM, PYBOP)
    }
    fallbacks = Counter(
        str(r["attributes"]["fallback_reason"]).split(":")[0]
        for r in fits
        if r["attributes"]["order"] == 1 and r["attributes"].get("fallback_reason")
    )
    return make_record(
        record_id="response.ecm_summary",
        record_type="response.ecm_summary",
        cell_id=cell_id,
        cycle_scope="file",
        source_intervals=[],
        attributes={
            **counts,
            **totals,
            "units_by_method": methods,
            "fallback_reasons": dict(sorted(fallbacks.items())),
            "units_in_file": first.get("units_in_file"),
            "units_fitted": first.get("units_fitted"),
            "ocv_source": first.get("ocv_source"),
            "not_provided_reasons_order1": dict(sorted(reasons[1].items())),
            "not_provided_reasons_order2": dict(sorted(reasons[2].items())),
            "fits": rows,
            "how_to_read": (
                "provided=false means the order is not supported by this unit's data; no value of a "
                "rejected order is stored. The values of a provided order are effective for the "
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

"""Closed-form equivalent-circuit parameters: recovery, honest refusal, method and fallback records.

The main method needs neither PyBOP nor a random start, so none of these tests needs the ecm extra
except the two that check the fallback to PyBOP itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synthetic_pulses as syn

from battery_feature_lab.analysis import ecm_fit
from battery_feature_lab.analysis.pulse_dcir import pulse_checkpoint
from battery_feature_lab.analysis.schema import (
    RESULTS_SCHEMA,
    SCHEMA_VERSION,
    SUMMARY_SCHEMA,
    AnalysisConfig,
)
from battery_feature_lab.analysis.summary import compile_summary
from battery_feature_lab.analysis.test_records import analyze_test_structure
from battery_feature_lab.analysis.writer import validate_payload

TRUTH = syn.TRUTH
PARAMETERS = {1: ("r0", "r1", "tau1"), 2: ("r0", "r1", "tau1", "r2", "tau2")}


def config(mode="auto"):
    return AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2), ecm_fit=mode)


def analyse(frame, mode="auto"):
    return analyze_test_structure(frame, config(mode), cell_id="synthetic")


def fits(records, order=None):
    found = [r for r in records if r["record_type"] == "response.ecm_fit" and "order" in r["attributes"]]
    return [r for r in found if order is None or r["attributes"]["order"] == order]


def value(record, name):
    return record["metrics"][name]["value"]


@pytest.fixture(scope="module")
def long_rest_records():
    """Three 10 s discharge pulses, each after a rest of 25 minutes (ten times the slow time constant)."""

    return analyse(syn.pulse_file([10.0, 10.0, 10.0], rest_s=1500.0), mode="closed_form")


def test_second_order_recovers_all_five_parameters_without_pybop(long_rest_records):
    second = fits(long_rest_records, 2)
    assert len(second) == 3
    for record in second:
        assert record["attributes"]["provided"], record["attributes"]["not_provided_reasons"]
        assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=0.01)
        assert value(record, "r1") == pytest.approx(TRUTH["r"][0], rel=0.02)
        assert value(record, "tau1") == pytest.approx(TRUTH["tau"][0], rel=0.02)
        assert value(record, "r2") == pytest.approx(TRUTH["r"][1], rel=0.02)
        assert value(record, "tau2") == pytest.approx(TRUTH["tau"][1], rel=0.02)
        assert value(record, "c1") == pytest.approx(TRUTH["tau"][0] / TRUTH["r"][0], rel=0.03)


def test_first_order_is_an_effective_branch_with_the_same_ohmic_resistance(long_rest_records):
    first = fits(long_rest_records, 1)
    assert first
    for record in first:
        assert record["attributes"]["provided"], record["attributes"]["not_provided_reasons"]
        assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=0.02)
        # One branch absorbs two: its time constant lies between theirs and its resistance is larger
        # than the fast one's, so it is not mistaken for either.
        assert TRUTH["tau"][0] < value(record, "tau1") < TRUTH["tau"][1]


def test_the_method_is_recorded_and_the_fallback_is_empty(long_rest_records):
    for record in fits(long_rest_records):
        assert record["attributes"]["method"] == "relaxation_closed_form"
        assert record["attributes"]["fallback_reason"] is None
        assert record["method"]["provider"] == "BFL"
        assert record["method"]["name"] == f"relaxation_closed_form_{record['attributes']['order']}rc"
        assert "pybop" not in record["method"]["provider_version"].lower()
        assert record["attributes"]["r0_anchor_s"] == pytest.approx(0.1)
        checkpoint = record["attributes"]["dc_resistance_checkpoint"]
        assert checkpoint["sample_times_s"] == pytest.approx([0.1])
        assert checkpoint["baseline_window_s"] == 2.0
        if checkpoint["baseline_rule"] == "rest_window":   # rests between pulses are logged every second
            assert 1 <= checkpoint["baseline_samples"] <= 3
        else:   # the first pulse follows a rest logged every 10 s: its last sample, flagged
            assert checkpoint["baseline_rule"] == "last_rest_sample" and checkpoint["baseline_samples"] == 1
            assert checkpoint["baseline_gap_s"] > 2.0
            assert "rest_baseline_last_sample_only" in record["quality"]["flags"]
        assert value(record, "r_dc_0_1s") > value(record, "r0")
    summary = next(r for r in long_rest_records if r["record_type"] == "response.ecm_summary")
    assert summary["attributes"]["units_by_method"] == {"relaxation_closed_form": 3, "pybop_thevenin": 0}
    assert summary["attributes"]["fallback_reasons"] == {}


@pytest.mark.parametrize("pulse_s", [2.0, 5.0, 20.0, 45.0])
def test_pulses_of_any_length_give_the_ohmic_resistance(pulse_s):
    """The duration is not fixed anywhere: a repeated pulse of any length is a pulse test."""

    records = analyse(syn.pulse_file([pulse_s] * 3, rest_s=1500.0), mode="closed_form")
    first = fits(records, 1)
    assert len(first) == 3
    for record in first:
        assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=0.02), record["attributes"]["pulses"]
        assert record["attributes"]["pulses"][0]["duration_s"] == pytest.approx(pulse_s, rel=0.05)


def test_fixed_time_resistance_uses_both_interpolations_and_the_rest_mean():
    elapsed = np.array([0.07, 0.13, 0.2])
    signal = {
        "t": np.r_[np.arange(11), 10 + elapsed],
        "i": np.r_[np.linspace(0.0, 0.0008, 11), [-4.9, -5.1, -5.0]],
        "v": np.r_[np.linspace(3.8, 3.81, 11), [3.6, 3.5, 3.49]],
        "step_clocks": {"step_time_s": np.r_[np.arange(11), elapsed]},
        "segments": [{"start": 0}],
    }
    pulse = {"start": 11, "end": 14, "segment": 1, "current_a": -5.0}
    measured, reason = pulse_checkpoint(
        signal, pulse, rest_current_threshold_a=0.001, plateau_tolerance=0.05
    )
    assert reason is None
    assert measured["sample_times_s"] == pytest.approx([0.07, 0.13])
    assert measured["onset_time_s"] == pytest.approx(10.0)
    # the baseline is the rest samples in the last 2 s before the step (t = 8, 9, 10 s), not a count of samples
    assert measured["baseline_samples"] == 3 and measured["baseline_rule"] == "rest_window"
    assert measured["value_ohm"] == pytest.approx((3.55 - 3.809) / (-5.0 - 0.00072))

    signal["i"][11] = -2.0
    measured, reason = pulse_checkpoint(
        signal, pulse, rest_current_threshold_a=0.001, plateau_tolerance=0.05
    )
    assert measured is None
    assert reason == "dcir_bracket_not_on_current_plateau"


def test_noisy_data_give_honest_uncertainties():
    """With 0.2 mV of noise, whatever is provided lies within a few reported standard errors of the truth."""

    frame = syn.pulse_file([20.0, 20.0, 20.0], rest_s=1500.0)
    noisy = frame.with_columns(
        voltage_v=frame["voltage_v"] + np.random.default_rng(3).standard_normal(frame.height) * 2e-4
    )
    records = analyse(noisy, mode="closed_form")
    provided = [r for r in fits(records) if r["attributes"]["provided"]]
    assert provided, [(r["record_id"], r["attributes"]["not_provided_reasons"]) for r in fits(records)]
    for record in provided:
        assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=0.05)
        se = record["attributes"]["relative_standard_error"]
        if record["attributes"]["order"] == 2:
            for name, truth in (("r1", TRUTH["r"][0]), ("tau1", TRUTH["tau"][0]), ("r2", TRUTH["r"][1]), ("tau2", TRUTH["tau"][1])):
                assert abs(value(record, name) - truth) <= 4.0 * se[name] * value(record, name), (record["record_id"], name)


def _edit_pulses(frame, edit):
    """Copy of ``frame`` with ``edit(voltage, start, end)`` applied to every discharge pulse (rows [start, end))."""

    voltage = frame["voltage_v"].to_numpy().copy()
    current = frame["current_a"].to_numpy()
    active = (current < -1e-3).astype(int)
    starts = np.flatnonzero(np.diff(active, prepend=0) == 1)
    ends = np.flatnonzero(np.diff(active, append=0) == -1) + 1
    # The long discharge to empty in the preparation is not a pulse: keep only short runs.
    for start, end in zip(starts, ends):
        if end - start < 200:
            edit(voltage, start, end)
    return frame.with_columns(pl.Series("voltage_v", voltage))


def test_a_part_way_voltage_at_the_edge_does_not_replace_the_fixed_checkpoint():
    """The Neware-style first sample is at 0 s, while the fixed checkpoint is at 0.1 s."""

    frame = syn.pulse_file([10.0] * 3, rest_s=1500.0)

    def part_way(voltage, start, end):
        voltage[start] = voltage[start - 1] + 0.4 * (voltage[start + 1] - voltage[start - 1])

    records = analyse(_edit_pulses(frame, part_way), mode="closed_form")
    second = fits(records, 2)
    assert len(second) == 3
    for record in second:
        assert record["attributes"]["r0_anchor_s"] == pytest.approx(0.1)
        assert record["attributes"]["provided"], record["attributes"]["not_provided_reasons"]
        assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=0.02)
        assert value(record, "r_dc_0_1s") > value(record, "r0")


def test_the_pulse_end_check_is_recorded_and_small_where_the_circuit_is_exact(long_rest_records):
    for record in fits(long_rest_records):
        # Two branches in the data: the second order is exact up to the open-circuit voltage change in the
        # last half sample interval (0.3 mV here, which the check does not model), the first order an
        # effective branch that is close.
        limit = 0.02 if record["attributes"]["order"] == 2 else 0.05
        assert record["attributes"]["pulse_end_error_fraction"] < limit
        assert abs(record["attributes"]["pulse_end_observed_mv"]) > 10.0
        if record["attributes"]["order"] == 2:
            assert abs(record["attributes"]["pulse_end_error_mv"]) < 0.6


def test_parameters_that_do_not_reproduce_the_pulse_are_refused_and_store_no_value():
    """A deviation at the end of the pulse that the relaxation does not show (here 30 mV in the last 3 samples
    of every pulse, about half of its overpotential) is in the pulse but in no parameter: not provided."""

    frame = syn.pulse_file([10.0] * 3, rest_s=1500.0)

    def bump(voltage, start, end):
        voltage[end - 3 : end] -= 0.03

    records = analyse(_edit_pulses(frame, bump), mode="closed_form")
    found = fits(records)
    assert found
    for record in found:
        assert not record["attributes"]["provided"]
        assert "pulse_end_not_reproduced" in record["attributes"]["not_provided_reasons"]
        assert record["attributes"]["pulse_end_error_fraction"] > 0.1
        assert record["metrics"]["r_dc_0_1s"]["status"] == "ok"
        for name in PARAMETERS[record["attributes"]["order"]]:
            assert record["metrics"][name]["value"] is None


@pytest.fixture(scope="module")
def short_rest_records():
    return analyse(syn.pulse_file([10.0, 10.0, 10.0], rest_s=120.0), mode="closed_form")


def test_a_short_rest_refuses_the_slow_branch_and_stores_no_value_for_it(short_rest_records):
    second = fits(short_rest_records, 2)
    assert second
    for record in second:
        assert not record["attributes"]["provided"]
        reasons = record["attributes"]["not_provided_reasons"]
        assert any(r.endswith("window_shorter_than_2_tau") for r in reasons), reasons
        for name in PARAMETERS[2]:
            assert record["metrics"][name]["value"] is None
            assert record["metrics"][name]["status"] == "not_computable"
        assert not any(key in record["attributes"] for key in ("r0", "r1", "tau1", "parameters"))


def test_a_verdict_of_not_determined_is_final_and_does_not_go_to_pybop(monkeypatch, short_rest_records):
    """The method is fixed by the structure of the unit, not shopped for by the outcome."""

    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (_ for _ in ()).throw(AssertionError("PyBOP asked")))
    records = analyse(syn.pulse_file([10.0, 10.0, 10.0], rest_s=120.0), mode="auto")
    assert fits(records)
    assert {r["attributes"]["method"] for r in fits(records)} == {"relaxation_closed_form"}
    assert {r["attributes"]["fallback_reason"] for r in fits(records)} == {None}


def test_single_pulses_do_not_need_pybop_in_auto_mode(monkeypatch):
    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (False, "ModuleNotFoundError: pybop"))
    records = analyse(syn.pulse_file([10.0, 10.0, 10.0], rest_s=1500.0), mode="auto")
    assert all(r["attributes"]["provided"] for r in fits(records, 2))
    assert not [r for r in records if r["record_id"] == "response.ecm_fit:unavailable"]


def test_a_chain_of_pulses_is_not_fitted_by_the_closed_form(monkeypatch):
    """The second pulse of a chain does not start from rest; ``closed_form`` says so and stops."""

    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (_ for _ in ()).throw(AssertionError("PyBOP asked")))
    records = analyse(syn.chain_file(), mode="closed_form")
    chains = fits(records)
    assert chains
    for record in chains:
        assert len(record["attributes"]["pulses"]) == 2
        assert record["attributes"]["method"] == "relaxation_closed_form"
        assert not record["attributes"]["provided"]
        assert "multi_pulse_unit" in record["attributes"]["not_provided_reasons"]
        assert record["metrics"]["r0"]["value"] is None


def test_a_chain_without_pybop_is_not_provided_and_says_both_reasons(monkeypatch):
    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (False, "ModuleNotFoundError: pybop"))
    records = analyse(syn.chain_file(), mode="auto")
    chains = fits(records)
    assert chains
    for record in chains:
        a = record["attributes"]
        assert a["method"] == "pybop_thevenin"
        assert a["fallback_reason"] == "multi_pulse_unit"
        assert not a["provided"]
        assert a["not_provided_reasons"] == ["pybop_not_importable"]
        assert record["metrics"]["r0"]["value"] is None


def test_a_chain_goes_to_pybop_when_it_is_installed():
    pytest.importorskip("pybop", reason="the ecm extra is not installed")
    records = analyse(syn.chain_file(chains=2), mode="auto")
    chains = fits(records)
    assert chains
    for record in chains:
        assert record["attributes"]["method"] == "pybop_thevenin"
        assert record["attributes"]["fallback_reason"] == "multi_pulse_unit"
        assert record["method"]["provider"] == "PyBOP"
    summary = next(r for r in records if r["record_type"] == "response.ecm_summary")
    assert summary["attributes"]["fallback_reasons"] == {"multi_pulse_unit": len({r["attributes"]["unit"] for r in chains})}


def test_a_numerical_failure_falls_back_to_pybop_and_says_why(monkeypatch):
    pytest.importorskip("pybop", reason="the ecm extra is not installed")
    monkeypatch.setattr(
        ecm_fit, "fit_closed_form",
        lambda data, n_rc, **kw: {"n_rc": n_rc, "failed": True, "errors": ["no_finite_solution"]},
    )
    records = analyse(syn.pulse_file([10.0] * 3, rest_s=1500.0), mode="auto")
    found = fits(records)
    assert found
    for record in found:
        assert record["attributes"]["method"] == "pybop_thevenin"
        assert record["attributes"]["fallback_reason"] == "closed_form_failed: no_finite_solution"


def test_a_numerical_failure_in_closed_form_mode_is_reported_not_hidden(monkeypatch):
    monkeypatch.setattr(
        ecm_fit, "fit_closed_form",
        lambda data, n_rc, **kw: {"n_rc": n_rc, "failed": True, "errors": ["no_finite_solution"]},
    )
    records = analyse(syn.pulse_file([10.0] * 3, rest_s=1500.0), mode="closed_form")
    for record in fits(records):
        assert record["attributes"]["method"] == "relaxation_closed_form"
        assert not record["attributes"]["provided"]
        assert "optimiser_failed" in record["attributes"]["not_provided_reasons"]
        assert record["metrics"]["r0"]["value"] is None


def test_samples_starting_after_0_1_s_anchor_r0_at_the_first_settled_sample(monkeypatch):
    """No sample brackets 0.1 s: the 0.1 s DC resistance stays unavailable, and R0 is anchored at 0.15 s."""

    frame = syn.pulse_file([10.0] * 3, rest_s=1500.0, dt=0.05).filter(
        (pl.col("current_a") >= -3.0) | (pl.col("step_time_s") > 0.1)
    )
    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (False, "PyBOP not installed"))
    for mode in ("closed_form", "auto"):
        found = fits(analyse(frame, mode=mode))
        assert len(found) == 6
        for record in found:
            attrs = record["attributes"]
            assert attrs["method"] == ecm_fit.CLOSED_FORM and attrs["fallback_reason"] is None
            assert record["metrics"]["r_dc_0_1s"]["value"] is None
            assert record["metrics"]["r_dc_0_1s"]["reason"] == "dcir_time_not_bracketed"
            assert attrs["r0_anchor"] == "first_valid_sample"
            assert attrs["r0_anchor_s"] == pytest.approx(0.15)
            assert attrs["provided"], attrs["not_provided_reasons"]
            assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=0.02)
            assert attrs["r0_anchor_sample"]["uncorrected_ohm"] > value(record, "r0")


def test_scipy_nonconvergence_triggers_fallback_and_keeps_measured_dcir(monkeypatch):
    from scipy import optimize

    least_squares = optimize.least_squares

    def stop_early(*args, **kwargs):
        result = least_squares(*args, **{**kwargs, "max_nfev": 1})
        assert not result.success and np.all(np.isfinite(result.x))
        return result

    monkeypatch.setattr(optimize, "least_squares", stop_early)
    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (False, "PyBOP not installed"))
    records = fits(analyse(syn.pulse_file([10.0] * 3, rest_s=1500.0)))
    assert len(records) == 6
    for record in records:
        assert "least_squares did not converge" in record["attributes"]["fallback_reason"]
        assert record["metrics"]["r_dc_0_1s"]["status"] == "ok"
        assert record["metrics"]["r0"]["value"] is None


def test_records_and_summary_validate_against_the_schemas(long_rest_records, short_rest_records):
    for records in (long_rest_records, short_rest_records):
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": "test-run",
            "cell_id": "synthetic",
            "source": {},
            "configuration": {},
            "records": records,
        }
        errors = [e for e in validate_payload(payload, RESULTS_SCHEMA) if "source" not in e and "configuration" not in e]
        assert errors == []
        summary = compile_summary(records, run_id="test-run", cell_id="synthetic")
        assert validate_payload(summary, SUMMARY_SCHEMA) == []


def test_modes_are_validated_and_off_writes_nothing():
    with pytest.raises(ValueError, match="ecm_fit must be one of"):
        AnalysisConfig(ecm_fit="sometimes")
    off = analyse(syn.pulse_file([10.0] * 3, rest_s=1500.0), mode="off")
    assert not [r for r in off if r["record_type"] == "response.ecm_fit"]


def test_the_closed_form_does_not_use_the_ocv_slope_or_the_capacity():
    """The relaxation has a constant OCV and the step needs none: a file with no capacity still gives values."""

    frame = syn.pulse_file([10.0] * 3, rest_s=1500.0)
    cfg = AnalysisConfig(rest_current_threshold_a=1e-3, ecm_fit="closed_form")  # no voltage limits declared
    records = analyze_test_structure(frame, cfg, cell_id="synthetic")
    second = fits(records, 2)
    assert second
    assert all(r["attributes"]["provided"] for r in second), [r["attributes"]["not_provided_reasons"] for r in second]


def test_every_pulse_unit_is_fitted_with_no_cap_on_their_number():
    # 48 single pulses: more than the 40 units an earlier version fitted at most, chosen evenly in time
    frame = syn.pulse_file([2.0] * 48, current=1.0, rest_s=60.0, dt=0.1)
    records = analyse(frame)
    summary = next(r for r in records if r["record_type"] == "response.ecm_summary")["attributes"]
    assert summary["units_in_file"] == summary["units_fitted"] == 48
    units = {r["attributes"]["unit"] for r in records if r["record_type"] == "response.ecm_fit" and "unit" in r["attributes"]}
    assert len(units) == 48


def test_the_unit_cap_policy_no_longer_exists():
    with pytest.raises(ValueError, match="unknown analysis_policy keys"):
        AnalysisConfig(analysis_policy={"ecm_max_fits": 100})


def _sparse_rest_signal(rest_dt):
    """Six rest samples logged every ``rest_dt`` seconds, then a pulse sampled every 0.05 s."""
    rest_t = np.arange(6) * rest_dt
    onset = rest_t[-1] + 30.0   # the rest's last sample is 30 s before the step
    elapsed = np.arange(1, 6) * 0.05
    return {
        "t": np.r_[rest_t, onset + elapsed],
        "i": np.r_[np.zeros(6), np.full(5, -5.0)],
        "v": np.r_[np.linspace(3.79, 3.80, 6), [3.55, 3.54, 3.535, 3.53, 3.525]],
        "step_clocks": {"step_time_s": np.r_[rest_t, elapsed]},
        "segments": [{"start": 0}],
    }, {"start": 6, "end": 11, "segment": 1, "current_a": -5.0}


def test_a_sparsely_logged_rest_gives_its_last_sample_as_the_baseline():
    """LG HG2 at 45 C logs its rests once a minute: six samples in 240 s. An earlier version wanted 11 rest
    samples and refused the pulse; the baseline is the last 2 s of the rest, or its last sample when it has none."""

    signal, pulse = _sparse_rest_signal(60.0)
    measured, reason = pulse_checkpoint(signal, pulse, rest_current_threshold_a=0.001, plateau_tolerance=0.05)
    assert reason is None
    assert measured["baseline_rule"] == "last_rest_sample" and measured["baseline_samples"] == 1
    assert measured["baseline_v"] == pytest.approx(3.80)
    assert measured["baseline_gap_s"] == pytest.approx(30.0)
    assert measured["value_ohm"] == pytest.approx((3.54 - 3.80) / -5.0)


def test_the_baseline_window_is_time_not_a_count_of_samples():
    """At 0.1 s logging 2 s hold 20 samples; at 1 s, 2 or 3."""

    rest_t = np.arange(0, 30, 0.1)
    elapsed = np.arange(1, 6) * 0.05
    signal = {
        "t": np.r_[rest_t, rest_t[-1] + elapsed], "i": np.r_[np.zeros(rest_t.size), np.full(5, -5.0)],
        "v": np.r_[np.full(rest_t.size, 3.8), [3.55, 3.54, 3.535, 3.53, 3.525]],
        "step_clocks": {"step_time_s": np.r_[rest_t, elapsed]}, "segments": [{"start": 0}],
    }
    pulse = {"start": rest_t.size, "end": rest_t.size + 5, "segment": 1, "current_a": -5.0}
    measured, _ = pulse_checkpoint(signal, pulse, rest_current_threshold_a=0.001, plateau_tolerance=0.05)
    assert measured["baseline_rule"] == "rest_window" and 20 <= measured["baseline_samples"] <= 21
    assert measured["baseline_test_times_s"][-1] - measured["baseline_test_times_s"][0] <= 2.0 + 1e-9


def _with_step_index(frame, split_times=()):
    """A step index that changes with the current and also at each of ``split_times``: a cycler that logs one rest
    as several programme steps."""

    current = frame["current_a"].to_numpy()
    t = frame["test_time_s"].to_numpy()
    level = np.sign(np.round(current, 6))
    change = np.r_[False, level[1:] != level[:-1]]
    for split in split_times:
        change |= np.r_[False, (t[1:] >= split) & (t[:-1] < split)]
    return frame.with_columns(pl.Series("step_index", np.cumsum(change) + 1))


def test_a_rest_logged_as_several_steps_is_one_rest_before_and_after_the_pulse():
    """The Arbin sodium-ion files split the rest after a charge pulse into 16 s and 119 s; LG HG2 ends it with a 5 s
    step. The relaxation window and the rest before the next pulse span every piece."""

    plain = syn.pulse_file([10.0, 10.0, 10.0], rest_s=1500.0)
    t = plain["test_time_s"].to_numpy()
    i = plain["current_a"].to_numpy()
    ends = t[1:][(i[:-1] != 0) & (i[1:] == 0)]   # the turn-off of each pulse
    split = _with_step_index(plain, split_times=[end + 20.0 for end in ends])
    whole = fits(analyse(_with_step_index(plain), mode="closed_form"), 1)
    pieces = fits(analyse(split, mode="closed_form"), 1)
    assert len(pieces) == len(whole) == 3
    for a, b in zip(whole, pieces):
        assert b["attributes"]["rest_after_pieces"] == 2 and a["attributes"]["rest_after_pieces"] == 1
        assert b["attributes"]["rest_after_s"] == pytest.approx(a["attributes"]["rest_after_s"], abs=1.0)
        assert b["attributes"]["relaxation_window_s"] == pytest.approx(a["attributes"]["relaxation_window_s"], abs=1.0)
        assert b["attributes"]["rest_before_s"] == pytest.approx(a["attributes"]["rest_before_s"], abs=1.0)
        for name in PARAMETERS[1]:
            assert value(b, name) == pytest.approx(value(a, name), rel=1e-6)


def test_a_branch_the_pulse_barely_charges_is_refused():
    """A 2 s pulse charges the 150 s branch to 1.3 %: the second order is refused for it, with the excitation recorded."""

    records = fits(analyse(syn.pulse_file([2.0, 2.0, 2.0], rest_s=1500.0), mode="closed_form"), 2)
    assert records
    for record in records:
        excitation = record["attributes"]["branch_excitation"]
        assert min(excitation.values()) < 0.05
        assert "branch2:branch_excitation_below_min" in record["attributes"]["not_provided_reasons"]
        for name in PARAMETERS[2]:
            assert value(record, name) is None


def _anchor_file(truth):
    """Full cycle, then at each level a 10 % SOC step at 0.5C, an hour's rest and a 10 s discharge pulse with a 60 s
    rest: an HPPC test whose slow branch outlasts the window after the pulse."""

    rec = syn.Recorder(truth=truth)
    syn._base(rec)
    for _ in range(4):
        rec.step(720, -1.0, 10.0)
        rec.step(3600, 0.0, 10.0)
        rec.step(10, -4.0, 0.1)
        rec.step(60, 0.0, 0.1)
    return rec.frame()


def test_the_ocv_anchor_is_measured_and_bounds_the_resistance_slower_than_the_window():
    truth = {**TRUTH, "r": (0.003, 0.004), "tau": (10.0, 600.0)}
    records = fits(analyse(_anchor_file(truth), mode="closed_form"))
    pulses = [r for r in records if r["attributes"]["pulses"][0]["duration_s"] == pytest.approx(10.0)]
    assert pulses
    delta_soc = -4.0 * 10.0 / 3600.0 / truth["capacity_ah"]
    provided = []
    for record in pulses:
        anchor = record["attributes"]["ocv_anchor"]
        assert anchor["status"] == "computed", anchor
        assert anchor["delta_soc"] == pytest.approx(delta_soc, rel=1e-3)
        assert anchor["ocv_slope_v_per_soc"] == pytest.approx(truth["ocv_slope"], rel=1e-3)
        assert anchor["anchor_v"] == pytest.approx(anchor["rest_end_v"] + truth["ocv_slope"] * delta_soc, abs=1e-5)
        if record["attributes"]["provided"]:
            provided.append(record)
    assert provided
    for record in provided:
        bound = value(record, "r_unresolved_min")
        assert bound is not None and 0 < bound <= truth["r"][1]
        assert "relaxation_incomplete_in_window" in record["quality"]["flags"]


def test_no_ocv_anchor_after_a_step_of_the_other_direction():
    """The first pulse of pulse_file follows a full charge: across the hysteresis gap the rest voltage is not the
    discharge branch's OCV."""

    records = fits(analyse(syn.pulse_file([10.0, 10.0, 10.0], rest_s=3600.0), mode="closed_form"), 1)
    first = min(records, key=lambda r: r["source_intervals"][0]["start_time_s"])
    assert first["attributes"]["ocv_anchor"] == {
        "status": "not_computed", "rest_before_s": pytest.approx(3600.0, abs=10.0),
        "reason": "direction_reversal_before_the_rest",
    }
    assert first["metrics"]["r_unresolved_min"]["value"] is None

"""Test structure: pulses of any length, accidents, GITT, low-rate runs, SOC basis, OCV sources."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synthetic_pulses as syn

from battery_feature_lab.analysis import test_structure as ts
from battery_feature_lab.analysis.schema import AnalysisConfig

CONFIG = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2))


def structure(frame, config=CONFIG):
    signal = ts.build_signal(frame, config)
    runs = ts.merge_runs(signal)
    limits = ts.voltage_limits(runs, config.voltage_limits_v, config.policy("voltage_limit_tolerance_v"))
    basis = ts.soc_basis(signal, runs, limits, config.nominal_capacity_ah)
    return signal, runs, limits, basis


@pytest.mark.parametrize("duration", [2.0, 5.0, 20.0, 45.0])
def test_regular_pulses_of_any_length_are_a_pulse_test(duration):
    frame = syn.pulse_file([duration] * 6)
    signal, _, _, basis = structure(frame)
    found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert len(found["accepted"]) == 6
    assert len(found["blocks"]) == 1
    assert {round(p["duration_s"]) for p in found["accepted"]} == {round(duration)}


def test_a_single_step_is_an_accident_not_a_pulse_test():
    frame = syn.pulse_file([5.0])
    signal, _, _, basis = structure(frame)
    found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert found["accepted"] == []
    assert any("fewer_than_3_steps_of_equal_duration" in r["reasons"] for r in found["rejected"])


def test_unverified_soc_levels_do_not_turn_a_pulse_set_into_hppc():
    from battery_feature_lab.analysis.test_records import analyze_test_structure

    frame = syn.hppc_file(soc_levels=5)
    for voltage_limits, expected in ((None, "pulse_set"), ((3.0, 4.2), "hppc_like")):
        config = AnalysisConfig(
            rest_current_threshold_a=1e-3, voltage_limits_v=voltage_limits, ecm_fit="off"
        )
        blocks = [
            record["attributes"]
            for record in analyze_test_structure(frame, config, cell_id="synthetic")
            if record["record_type"] == "operation.pulse_block"
        ]
        assert any(block["soc_levels_5_percent"] >= 3 for block in blocks)
        assert {block["kind"] for block in blocks} == {expected}


def test_two_equal_steps_are_not_enough_and_irregular_durations_are_rejected():
    for durations in ([5.0, 5.0], [3.0, 7.0, 12.0, 19.0, 31.0]):
        signal, _, _, basis = structure(syn.pulse_file(durations))
        found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
        assert found["accepted"] == []


def test_steps_that_move_much_charge_are_not_pulses():
    frame = syn.pulse_file([600.0] * 4)  # 4 A for 10 min is more than the capacity
    signal, _, _, basis = structure(frame)
    found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert found["accepted"] == []
    assert any("moves_more_charge_than_a_pulse" in r["reasons"] for r in found["rejected"])


def test_soc_basis_is_anchored_by_measured_full_charge_and_discharge():
    signal, _, limits, basis = structure(syn.hppc_file(soc_levels=2))
    assert basis["status"] == "anchored_by_measured_full_charge_and_discharge"
    assert limits["basis"] == "declared"
    assert basis["capacity_discharge_ah"] == pytest.approx(2.0, rel=1e-3)
    assert basis["capacity_charge_ah"] == pytest.approx(2.0, rel=1e-3)
    soc = basis["soc"]
    first_pulse = ts.find_pulses(signal, 2.0, CONFIG)["accepted"][0]
    assert soc[first_pulse["start"]] == pytest.approx(1.0, abs=0.01)


def test_a_short_charge_pulse_that_touches_the_upper_voltage_is_not_a_full_charge():
    _, runs, _, basis = structure(syn.top_pulse_file())
    pulse = next(r for r in runs if r["phase"] == "charge" and r["q_abs_ah"] < 0.1 and r["v_end"] > 4.18)
    assert all(a["index"] != pulse["end"] - 1 for a in basis["anchors"])
    assert basis["capacity_discharge_ah"] == pytest.approx(2.0, rel=3e-3)


def test_capacity_is_measured_between_the_nearest_anchors_of_opposite_states():
    # The cell is used between two full charges and the use is not logged: only the charge from the
    # empty cell to the first full charge measures the capacity (up to the second one it is 3.2 Ah).
    _, _, _, basis = structure(syn.repeated_full_charge_file(log_use=False))
    # (within one 10 s sample of the synthetic recorder: 0.14 %)
    assert basis["capacity_charge_ah"] == pytest.approx(2.0, rel=3e-3)
    assert basis["capacity_discharge_ah"] == pytest.approx(2.0, rel=3e-3)
    assert [a["soc"] for a in basis["anchors"]] == [0.0, 1.0, 1.0, 0.0]


def test_state_of_charge_between_two_full_charges_counts_the_logged_use():
    _, _, _, basis = structure(syn.repeated_full_charge_file(log_use=True))
    first_full, second_full = [a["index"] for a in basis["anchors"] if a["soc"] == 1.0]
    assert second_full > first_full
    low = float(np.nanmin(basis["soc"][first_full : second_full + 1]))
    assert low == pytest.approx(0.4, abs=0.02)
    assert basis["soc"][second_full] == pytest.approx(1.0, abs=0.01)


def test_charge_and_discharge_capacities_that_disagree_are_flagged():
    import polars as pl

    from battery_feature_lab.analysis.test_records import analyze_test_structure

    frame = syn.hppc_file(soc_levels=1)
    frame = frame.with_columns(
        pl.when(pl.col("current_a") < 0).then(pl.col("current_a") * 1.2).otherwise(pl.col("current_a")).alias("current_a")
    )
    config = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2), ecm_fit="off")
    record = next(r for r in analyze_test_structure(frame, config, cell_id="x") if r["record_type"] == "operation.soc_basis")
    assert "charge_and_discharge_capacity_differ" in record["quality"]["flags"]
    assert record["quality"]["status"] == "warning"
    clean = syn.hppc_file(soc_levels=1)
    record = next(r for r in analyze_test_structure(clean, config, cell_id="x") if r["record_type"] == "operation.soc_basis")
    assert record["quality"]["flags"] == []


def test_a_run_that_does_not_reach_the_cell_cutoff_is_not_an_anchor():
    config = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(2.5, 4.5))
    _, _, _, basis = structure(syn.hppc_file(soc_levels=1), config)
    assert basis["status"] == "not_available"
    assert basis["anchors"] == []


def test_undeclared_limits_are_inferred_only_when_runs_repeat():
    config = AnalysisConfig(rest_current_threshold_a=1e-3)
    _, _, limits, _ = structure(syn.low_rate_file(), config)
    assert limits["basis"] == "inferred_from_repeated_run_ends"
    _, _, limits, _ = structure(syn.hppc_file(soc_levels=1), config)
    assert limits["basis"] == "not_verified"


def test_anchors_on_end_voltages_that_nothing_confirms_are_named_as_such():
    config = AnalysisConfig(rest_current_threshold_a=1e-3)  # no limits declared, no repeated large runs
    _, _, limits, basis = structure(syn.hppc_file(soc_levels=1), config)
    assert limits["basis"] == "not_verified"
    assert basis["status"] == "anchored_on_unverified_end_voltages"
    assert "cutoff_voltage_not_verified" in basis["reasons"]
    _, _, limits, basis = structure(syn.hppc_file(soc_levels=1))
    assert basis["status"] == "anchored_by_measured_full_charge_and_discharge"


def test_gitt_is_found_and_its_steps_are_not_pulses():
    signal, _, _, basis = structure(syn.gitt_file())
    pulses = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    groups = ts.find_gitt(signal, basis["reference_capacity_ah"], CONFIG)
    assert pulses["accepted"] == []
    assert len(groups) == 1 and len(groups[0]) == 8


def test_equal_steps_separated_by_charging_are_not_one_titration():
    signal, _, _, basis = structure(syn.repeated_step_file())
    assert ts.find_gitt(signal, basis["reference_capacity_ah"], CONFIG) == []


def test_low_rate_runs_keep_both_branches_apart_as_measured_samples():
    frame = syn.low_rate_file()
    signal, runs, _, basis = structure(frame)
    low = ts.find_low_rate_runs(runs, basis["reference_capacity_ah"], CONFIG)
    assert {r["phase"] for r in low} == {"charge", "discharge"}
    sources = ts.ocv_sources(signal, basis["soc"], [], [], low, CONFIG)
    assert set(sources) == {"low_rate"}
    branches = sources["low_rate"]["branches"]
    assert set(branches) == {"charge", "discharge"}   # never averaged
    soc, volts = basis["soc"], signal["v"]
    for phase, points in branches.items():
        run = next(r for r in low if r["phase"] == phase)
        recorded = set(zip(soc[run["start"]:run["end"]].round(12), volts[run["start"]:run["end"]].round(12)))
        assert all((round(p["soc"], 12), round(p["voltage_v"], 12)) in recorded for p in points)   # measured samples
        assert points[0]["soc"] == pytest.approx(min(soc[run["start"]:run["end"]]))
        assert points[-1]["soc"] == pytest.approx(max(soc[run["start"]:run["end"]]))
    for direction in ("charge", "discharge"):
        slope = ts.ocv_slope_v_per_soc(sources["low_rate"], 0.5, direction=direction)
        assert slope == pytest.approx(syn.TRUTH["ocv_slope"], rel=0.05)


def test_ocv_sources_stay_separate_and_the_one_present_is_used():
    frame = syn.hppc_file(soc_levels=3)
    signal, _, _, basis = structure(frame)
    pulses = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    sources = ts.ocv_sources(signal, basis["soc"], pulses["blocks"], [], [], CONFIG)
    assert list(sources) == ["pulse_rest"]
    assert ts.choose_ocv(sources) == "pulse_rest"
    assert ts.choose_ocv(sources, "gitt") == "pulse_rest"  # not present: the one present is used
    both = {**sources, "gitt": sources["pulse_rest"], "low_rate": sources["pulse_rest"]}   # choice by name only
    assert ts.choose_ocv(both) == "gitt"
    assert ts.choose_ocv(both, "low_rate") == "low_rate"
    assert ts.ocv_slope_v_per_soc(sources["pulse_rest"], 0.9) == pytest.approx(1.2, rel=1e-3)


def test_blocks_split_where_cycling_separates_two_reference_tests():
    rec = syn.Recorder()
    syn._base(rec)
    for _ in range(4):
        rec.step(10, -4.0, 0.5)
        rec.step(120, 0.0, 1.0)
    rec.charge_to_full(1.0)
    rec.discharge_to_empty(1.0)
    rec.charge_to_full(1.0)
    rec.step(3600, 0.0, 10.0)
    for _ in range(4):
        rec.step(10, -4.0, 0.5)
        rec.step(120, 0.0, 1.0)
    signal, _, _, basis = structure(rec.frame())
    found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert [len(b) for b in found["blocks"]] == [4, 4]


def test_policy_names_are_validated():
    with pytest.raises(ValueError):
        AnalysisConfig(analysis_policy={"pulse_min_group_size": 2.5})
    with pytest.raises(ValueError):
        AnalysisConfig(voltage_limits_v=(3.0, 3.0))
    with pytest.raises(ValueError):
        AnalysisConfig(ocv_source="nonsense")
    assert np.isclose(CONFIG.policy("pulse_max_capacity_fraction"), 0.05)


@pytest.mark.parametrize(
    "removed",
    [
        "current_step_pulse_max_s",
        "current_step_rest_min_s",
        "mode_pulse_max_duration_s",
        "mode_adjacent_rest_min_s",
    ],
)
def test_fixed_pulse_duration_policies_no_longer_exist(removed):
    with pytest.raises(ValueError):
        AnalysisConfig(analysis_policy={removed: 60.0})
    with pytest.raises(TypeError):
        AnalysisConfig(pulse_resistance_times_s=(10.0,))


def test_small_titration_steps_take_precedence_over_generic_pulses():
    rec = syn.Recorder()
    rec.step(180, 0.0, 1.0)
    for _ in range(5):
        rec.step(30, -1.0, 1.0)
        rec.step(180, 0.0, 1.0)
    signal = ts.build_signal(rec.frame(), CONFIG)
    (group,) = ts.find_gitt(signal, 1.0, CONFIG)
    pulses = ts.find_pulses(signal, 1.0, CONFIG, gitt_steps=frozenset(p["segment"] for p in group))
    assert len(group) == 5
    assert not pulses["accepted"]


def test_voltage_terminated_steps_cannot_be_used_as_timed_pulses():
    import polars as pl

    frame = syn.pulse_file([5.0] * 6).with_columns(
        pl.lit("voltage_limit").alias("step_termination_reason")
    )
    signal, _, _, basis = structure(frame)
    pulses = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert not pulses["accepted"]
    assert any("step_ended_on_voltage_limit" in p["reasons"] for p in pulses["rejected"])


def test_repeated_undeclared_limits_keep_an_observed_window_basis():
    config = AnalysisConfig()
    _, _, limits, basis = structure(syn.low_rate_file(), config)
    assert limits["basis"] == "inferred_from_repeated_run_ends"
    assert basis["status"] == "anchored_on_unverified_end_voltages"
    assert basis["scale"] == "observed_window_only"


def test_ecm_only_adds_current_knots_and_thins_around_meaningful_edges():
    from battery_feature_lab.analysis.ecm_fit import _unit_window

    t = np.linspace(0.0, 30.0, 3001)
    current = np.where((t >= 5.0) & (t < 15.0), -2.0, 0.0)
    current += 1e-4 * np.sin(t)
    voltage = 3.7 + 0.01 * current
    signal = {"t": t, "i": current, "v": voltage, "segments": [
        {"phase": "rest"}, {"phase": "discharge"},
        {"phase": "rest", "duration_s": 15.0, "start": 1500, "end": 3001},
    ]}
    unit = {"pulses": [{"start": 500, "end": 1500, "segment": 1, "current_a": -2.0}]}
    window = _unit_window(signal, unit, 600.0)
    assert window is not None
    assert len(window["t"]) == len(window["v"]) == 500
    assert len(window["drive_t"]) > len(window["t"])
    assert len(window["solver_stops"]) == 4
    assert np.all(np.isin(window["solver_stops"], window["t"]))
    assert np.all(np.diff(window["drive_t"]) > 0)
    assert np.all(np.isin(window["v"], voltage))

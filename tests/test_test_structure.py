"""Test structure: pulses of any length, accidents, GITT, low-rate runs, SOC basis."""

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
            rest_current_threshold_a=1e-3, voltage_limits_v=voltage_limits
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
    config = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2))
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


def test_low_rate_runs_are_found():
    frame = syn.low_rate_file()
    _, runs, _, basis = structure(frame)
    low = ts.find_low_rate_runs(runs, basis["reference_capacity_ah"], CONFIG)
    assert {r["phase"] for r in low} == {"charge", "discharge"}


@pytest.mark.parametrize(("current", "rated", "low"), [
    (0.153249, 3.0, True), (0.250300, 5.0, True), (0.1989, 2.0, False), (0.50004, 5.0, False)])
def test_a_low_rate_is_c_20_or_slower(current, rated, low):
    """Recorded currents of C/20 discharges (bdc_000060, bdc_000014) and of C/10 discharges (bdc_000441, bdc_000305)."""
    config = AnalysisConfig(nominal_capacity_ah=rated)
    run = {"main_current_a": -current, "q_abs_ah": 0.95 * rated, "has_time_gap": False}
    assert bool(ts.find_low_rate_runs([run], rated, config)) is low


@pytest.mark.parametrize(("current", "low"), [(0.4, False), (0.1, True)])
def test_a_transition_sample_does_not_set_the_rate_of_a_run(current, low):
    """A run that starts with a 2.6 mA sample is a C/5 discharge at 0.4 A on 2 Ah, not a C/770 one."""
    _, runs, _, basis = structure(syn.transition_then_discharge_file(current))
    discharge = max((r for r in runs if r["phase"] == "discharge"), key=lambda r: r["q_abs_ah"])
    assert abs(discharge["first_current_a"]) < 0.01 and abs(discharge["main_current_a"]) == pytest.approx(current)
    found = [r for r in ts.find_low_rate_runs(runs, basis["reference_capacity_ah"], CONFIG) if r["phase"] == "discharge"]
    assert bool(found) is low
    if low:
        assert found[0]["c_rate"] == pytest.approx(current / basis["reference_capacity_ah"], rel=0.05)


@pytest.mark.parametrize(("rated", "found"), [(None, [True, False]), (2.0, [True, True])])
def test_a_rated_capacity_keeps_the_rate_of_a_test_while_the_cell_ages(rated, found):
    """Cell n031 of bdc_000441, rated 2 Ah: the same 0.1989 A discharge after 50 and after 500 cycles."""
    config = AnalysisConfig(rest_current_threshold_a=1e-3, nominal_capacity_ah=rated,
                            analysis_policy={"low_rate_max_c_rate": 0.1})
    runs = [{"main_current_a": -0.1989, "q_abs_ah": q, "has_time_gap": False} for q in (2.03725, 1.95141)]
    low = [ts.find_low_rate_runs([run], run["q_abs_ah"], config) for run in runs]
    assert [bool(x) for x in low] == found
    if rated:
        assert {x[0]["c_rate"] for x in low} == {0.1989 / 2.0}


def test_no_open_circuit_voltage_source_is_built():
    """BFL builds no OCV curve: no pulse-rest, low-rate or GITT source, and no slope."""

    from battery_feature_lab.analysis.test_records import analyze_test_structure

    for frame in (syn.low_rate_file(), syn.hppc_file(soc_levels=3)):
        types = {r["record_type"] for r in analyze_test_structure(frame, CONFIG, cell_id="synthetic")}
        assert "response.ocv_source" not in types
    for name in ("ocv_sources", "choose_ocv", "ocv_slope_v_per_soc"):
        assert not hasattr(ts, name)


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
    for removed in ("ocv_source", "ecm_fit"):
        with pytest.raises(TypeError):
            AnalysisConfig(**{removed: "auto"})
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


RISE = (0.2, 0.45, 0.65, 0.8, 0.9)


def test_a_pulse_whose_current_rises_to_its_plateau_is_judged_on_the_plateau():
    # A cycler whose current, or its reading of it, settles over the first seconds of a step: the 10 s, 9 A
    # discharge pulses of an Arbin HPPC on an LG HG2 cell read -1.7 A at 0.25 s and 95 % of the plateau at 3.5 s.
    signal, _, _, basis = structure(syn.ramped_pulse_file(pulses=4, ramp_fractions=RISE))
    found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert len(found["accepted"]) == 4
    for pulse in found["accepted"]:
        assert pulse["rise_samples"] == len(RISE)
        assert pulse["rise_s"] == pytest.approx(0.5 * len(RISE))
        assert pulse["current_a"] == pytest.approx(-4.0)


def test_a_rise_over_most_of_the_step_is_not_a_plateau():
    ramp = tuple(np.linspace(0.1, 0.9, 14))  # 7 s of rise in a 10 s step
    signal, _, _, basis = structure(syn.ramped_pulse_file(pulses=4, pulse_s=3.0, ramp_fractions=ramp))
    found = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    assert found["accepted"] == []
    short = [r for r in found["rejected"] if r["duration_s"] < 60]
    assert len(short) == 4
    assert all(r["reasons"] == ["current_reaches_plateau_too_late"] for r in short)


def test_only_a_current_climbing_to_its_plateau_is_a_rise():
    t = np.arange(20) * 0.5
    taper = np.linspace(2.0, 1.2, 20)  # a constant-voltage taper falls to its end: no rise
    assert ts.rise_to_plateau(taper, t, 0, 20, 0.05) == (0, 0.0)
    assert ts.rise_to_plateau(np.full(20, -3.0), t, 0, 20, 0.05) == (0, 0.0)
    rise = np.r_[-0.6, -1.5, -2.4, np.full(17, -3.0)]
    assert ts.rise_to_plateau(rise, t, 0, 20, 0.05) == (3, 1.5)
    assert ts.rise_to_plateau(rise[:4], t, 0, 4, 0.05) == (0, 0.0)  # too few samples to tell
    wobble = np.r_[-1.5, -0.5, -2.4, np.full(17, -3.0)]  # falling back ends the rise
    assert ts.rise_to_plateau(wobble, t, 0, 20, 0.05) == (1, 0.5)
    opposite = np.r_[0.8, -1.5, np.full(18, -3.0)]  # a sample of the other sign is not part of a rise
    assert ts.rise_to_plateau(opposite, t, 0, 20, 0.05) == (0, 0.0)


def test_pulse_blocks_say_which_pulses_rose_to_their_plateau():
    from battery_feature_lab.analysis.test_records import analyze_test_structure

    for frame, rising, longest in (
        (syn.ramped_pulse_file(pulses=4, ramp_fractions=RISE), 4, 0.5 * len(RISE)),
        (syn.hppc_file(soc_levels=5), 0, 0.0),
    ):
        records = analyze_test_structure(frame, CONFIG, cell_id="synthetic")
        block = next(r["attributes"] for r in records if r["record_type"] == "operation.pulse_block")
        pulses = [r for r in records if r["record_type"] == "response.pulse_dc_resistance"]
        assert pulses
        for pulse in pulses:
            interval = pulse["source_intervals"][0]
            assert interval["start_row"] < pulse["attributes"]["pulse_start_row"] <= interval["end_row"]
        assert pulses[0]["attributes"]["rise_s"] == pytest.approx(longest)
        assert block["pulses_with_current_rise"] == rising
        assert block["longest_current_rise_s"] == pytest.approx(longest)

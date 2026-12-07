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


def test_gitt_is_found_and_its_steps_are_not_pulses():
    signal, _, _, basis = structure(syn.gitt_file())
    pulses = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    groups = ts.find_gitt(signal, basis["reference_capacity_ah"], pulses["blocks"], CONFIG)
    assert pulses["accepted"] == []
    assert len(groups) == 1 and len(groups[0]) == 8


def test_low_rate_runs_are_found_and_both_branches_are_averaged():
    frame = syn.low_rate_file()
    signal, runs, _, basis = structure(frame)
    low = ts.find_low_rate_runs(runs, basis["reference_capacity_ah"], CONFIG)
    assert {r["phase"] for r in low} == {"charge", "discharge"}
    sources = ts.ocv_sources(signal, basis["soc"], [], [], low, CONFIG)
    assert set(sources) == {"low_rate"}
    assert "mean of the charge and the discharge" in sources["low_rate"]["branch"]
    slope = ts.ocv_slope_v_per_soc(sources["low_rate"], 0.5)
    assert slope == pytest.approx(syn.TRUTH["ocv_slope"], rel=0.05)


def test_ocv_sources_stay_separate_and_the_one_present_is_used():
    frame = syn.hppc_file(soc_levels=3)
    signal, _, _, basis = structure(frame)
    pulses = ts.find_pulses(signal, basis["reference_capacity_ah"], CONFIG)
    sources = ts.ocv_sources(signal, basis["soc"], pulses["blocks"], [], [], CONFIG)
    assert list(sources) == ["pulse_rest"]
    assert ts.choose_ocv(sources) == "pulse_rest"
    assert ts.choose_ocv(sources, "gitt") == "pulse_rest"  # not present: the one present is used
    both = {**sources, "gitt": sources["pulse_rest"], "low_rate": sources["pulse_rest"]}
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

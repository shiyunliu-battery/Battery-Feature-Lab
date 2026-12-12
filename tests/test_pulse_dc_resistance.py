"""The fixed-time 0.1 s DC resistance of every pulse, and nothing fitted beyond it.

BFL interpolates voltage and current at 0.1 s after the step began and divides the voltage change by the current
change against the rest baseline (Naylor Marlow, Chen and Wu 2024). It fits no equivalent circuit.
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synthetic_pulses as syn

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
CONFIG = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2))
# Wang et al., Zenodo 10.5281/zenodo.13836819 (CC BY 4.0); see data/pulse/make_arbin_na_excerpt.py.
EXCERPT = Path(__file__).parent / "data" / "pulse" / "arbin_na_pulse_excerpt.csv.gz"


def resistances(records):
    return [r for r in records if r["record_type"] == "response.pulse_dc_resistance"]


@pytest.fixture(scope="module")
def hppc_records():
    """A discharge and a charge pulse at each of five SOC levels, logged every 0.1 s, so a sample lies at 0.1 s."""

    return analyze_test_structure(syn.hppc_file(soc_levels=5, dt_pulse=0.1), CONFIG, cell_id="synthetic")


def test_every_pulse_has_its_own_record_charge_and_discharge(hppc_records):
    found = resistances(hppc_records)
    blocks = [r for r in hppc_records if r["record_type"] == "operation.pulse_block"]
    assert len(found) == sum(b["attributes"]["pulse_count"] for b in blocks)
    directions = [r["attributes"]["direction"] for r in found]
    # the charge pulse at 100 % SOC ends on the upper voltage limit and is not a pulse; every other pulse is
    assert directions.count("discharge") == 5 and directions.count("charge") == 4
    assert len({r["record_id"] for r in found}) == len(found)
    for record in found:
        attrs = record["attributes"]
        assert record["metrics"]["r_dc_0_1s"]["status"] == "ok"
        assert record["method"]["name"] == "fixed_time_dc_resistance_at_0_1_s"
        assert attrs["dc_resistance_checkpoint"]["target_s"] == 0.1
        assert attrs["dc_resistance_checkpoint"]["sample_times_s"] == pytest.approx([0.1])
        assert attrs["pulse_block_record_id"] == f"operation.pulse_block:{attrs['block']}"
        assert 0.0 < attrs["soc_start"] < 1.0
        assert attrs["duration_s"] == pytest.approx(10.0, rel=0.05)


def test_the_value_is_the_series_resistance_and_the_branches_charged_by_0_1_s(hppc_records):
    """The synthetic cell is an exact second-order circuit: at 0.1 s the voltage step holds R0 and the part of each
    branch charged by then, R_k (1 - exp(-0.1 / tau_k)), plus the OCV moved by 0.1 s of current."""

    expected = TRUTH["r0"] + sum(r * -np.expm1(-0.1 / tau) for r, tau in zip(TRUTH["r"], TRUTH["tau"]))
    for record in resistances(hppc_records):
        assert record["metrics"]["r_dc_0_1s"]["value"] == pytest.approx(expected, rel=0.01)


def test_no_equivalent_circuit_or_ocv_record_is_written(hppc_records):
    types = {r["record_type"] for r in hppc_records}
    assert not types & {"response.ecm_fit", "response.ecm_summary", "response.ocv_source"}
    for record in resistances(hppc_records):
        assert set(record["metrics"]) == {"r_dc_0_1s"}


def test_a_rest_logged_more_sparsely_than_2_s_is_flagged(hppc_records):
    """The discharge pulses follow a rest logged every 10 s: the baseline is its last sample, flagged. The charge
    pulses follow a rest logged every second: two or three samples in the last 2 s."""

    for record in resistances(hppc_records):
        checkpoint = record["attributes"]["dc_resistance_checkpoint"]
        if record["attributes"]["direction"] == "discharge":
            assert checkpoint["baseline_rule"] == "last_rest_sample"
            assert "rest_baseline_last_sample_only" in record["quality"]["flags"]
        else:
            assert checkpoint["baseline_rule"] == "rest_window" and 1 <= checkpoint["baseline_samples"] <= 3
            assert "rest_baseline_last_sample_only" not in record["quality"]["flags"]


def test_samples_too_far_apart_give_no_value_and_say_why():
    records = analyze_test_structure(syn.hppc_file(soc_levels=3, dt_pulse=0.5), CONFIG, cell_id="synthetic")
    found = resistances(records)
    assert found
    for record in found:
        metric = record["metrics"]["r_dc_0_1s"]
        assert metric["value"] is None and metric["reason"] == "dcir_bracket_wider_than_0_2_s"
        assert record["applicability"] == {"status": "not_computable", "reasons": ["dcir_bracket_wider_than_0_2_s"]}
    summary = next(r for r in records if r["record_type"] == "response.pulse_dc_resistance_summary")
    assert summary["metrics"]["computed_count"]["value"] == 0
    assert summary["attributes"]["rejection_counts_by_reason"] == {"dcir_bracket_wider_than_0_2_s": len(found)}


def test_the_summary_counts_each_direction(hppc_records):
    summary = next(r for r in hppc_records if r["record_type"] == "response.pulse_dc_resistance_summary")
    found = resistances(hppc_records)
    assert summary["metrics"]["pulse_count"]["value"] == len(found)
    assert summary["metrics"]["computed_count"]["value"] == len(found)
    assert summary["attributes"]["direction_counts"] == summary["attributes"]["computed_direction_counts"]
    assert summary["attributes"]["member_record_ids"] == [r["record_id"] for r in found]


def test_records_and_summary_validate_against_the_schemas(hppc_records):
    validate_payload(
        {"schema_version": SCHEMA_VERSION, "run_id": "r", "cell_id": "synthetic", "records": hppc_records},
        RESULTS_SCHEMA,
    )
    summary = compile_summary(hppc_records, run_id="r", cell_id="synthetic")
    validate_payload(summary, SUMMARY_SCHEMA)
    listed = {r["record_type"] for r in summary["dimensions"]["response"]}
    assert "response.pulse_dc_resistance_summary" in listed


def test_the_removed_settings_are_refused():
    for removed in ("ecm_plateau_tolerance", "ecm_max_fits", "ecm_first_sample_settle_fraction"):
        with pytest.raises(ValueError, match="unknown analysis_policy keys"):
            AnalysisConfig(analysis_policy={removed: 0.1})
    assert CONFIG.policy("dcir_plateau_tolerance") == pytest.approx(0.05)


# ---------------------------------------------------------------------------------------------------
# The checkpoint itself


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
    measured, reason = pulse_checkpoint(signal, pulse, rest_current_threshold_a=0.001, plateau_tolerance=0.05)
    assert reason is None
    assert measured["sample_times_s"] == pytest.approx([0.07, 0.13])
    assert measured["onset_time_s"] == pytest.approx(10.0)
    # the baseline is the rest samples in the last 2 s before the step (t = 8, 9, 10 s), not a count of samples
    assert measured["baseline_samples"] == 3 and measured["baseline_rule"] == "rest_window"
    assert measured["value_ohm"] == pytest.approx((3.55 - 3.809) / (-5.0 - 0.00072))

    signal["i"][11] = -2.0
    measured, reason = pulse_checkpoint(signal, pulse, rest_current_threshold_a=0.001, plateau_tolerance=0.05)
    assert measured is None
    assert reason == "dcir_bracket_not_on_current_plateau"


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
    """LG HG2 at 45 C logs its rests once a minute: six samples in 240 s. The baseline is the last 2 s of the rest,
    or its last sample when it has none."""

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


# ---------------------------------------------------------------------------------------------------
# Real data


@pytest.fixture(scope="module")
def arbin():
    with gzip.open(EXCERPT) as stream:
        raw = pl.read_csv(stream.read())
    frame = raw.select(
        pl.col("Test Time (s)").alias("test_time_s"),
        pl.col("Step Time (s)").alias("step_time_s"),
        pl.col("Current (A)").alias("current_a"),
        pl.col("Voltage (V)").alias("voltage_v"),
        pl.col("Step Index").alias("step_index"),
    ).with_row_index("_source_row").with_columns(pl.col("_source_row").alias("record_index"))
    config = AnalysisConfig(nominal_capacity_ah=10.0, voltage_limits_v=(1.5, 3.9))
    return raw, resistances(analyze_test_structure(frame, config, cell_id="hina-10ah-35c"))


def test_a_first_sample_after_0_1_s_is_not_used_in_place_of_the_checkpoint(arbin):
    """A 10 Ah HiNa sodium-ion cell on an Arbin tester logs the first sample of each pulse 0.2 to 0.4 ms after
    0.1 s, so no samples bracket 0.1 s. BFL gives no value there rather than another time's resistance."""

    raw, found = arbin
    assert len(found) >= 4
    times, steps = raw["Test Time (s)"].to_numpy(), raw["Step Time (s)"].to_numpy()
    for record in found:
        metric = record["metrics"]["r_dc_0_1s"]
        assert metric["value"] is None and metric["reason"] == "dcir_time_not_bracketed"
        row = int(np.flatnonzero(times >= record["attributes"]["time_s_at_start"])[0])
        assert 0.1 < steps[row] < 0.101

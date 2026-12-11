"""Pulse ECM on real data: a 10 Ah HiNa sodium-ion cell on an Arbin tester logs the first sample of each pulse
0.2 to 0.4 ms after the 0.1 s step time, so no samples bracket 0.1 s and R0 is anchored at that sample."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from battery_feature_lab.analysis.schema import AnalysisConfig
from battery_feature_lab.analysis.test_records import analyze_test_structure

# Wang et al., Zenodo 10.5281/zenodo.13836819 (CC BY 4.0); see data/ecm/make_arbin_na_excerpt.py.
EXCERPT = Path(__file__).parent / "data" / "ecm" / "arbin_na_pulse_excerpt.csv.gz"


@pytest.fixture(scope="module")
def raw():
    with gzip.open(EXCERPT) as stream:
        return pl.read_csv(stream.read())


@pytest.fixture(scope="module")
def provided(raw):
    frame = raw.select(
        pl.col("Test Time (s)").alias("test_time_s"),
        pl.col("Step Time (s)").alias("step_time_s"),
        pl.col("Current (A)").alias("current_a"),
        pl.col("Voltage (V)").alias("voltage_v"),
        pl.col("Step Index").alias("step_index"),
    ).with_row_index("_source_row").with_columns(pl.col("_source_row").alias("record_index"))
    config = AnalysisConfig(nominal_capacity_ah=10.0, voltage_limits_v=(1.5, 3.9))
    records = analyze_test_structure(frame, config, cell_id="hina-10ah-35c")
    return [r for r in records if r["record_type"] == "response.ecm_fit" and r["attributes"].get("provided")]


def test_r0_is_anchored_at_the_first_sample_and_the_0_1_s_value_is_not_backfilled(provided, raw):
    first = {r["attributes"]["r0_anchor_sample"]["sample_test_times_s"][0] for r in provided}
    times = raw["Test Time (s)"].to_numpy()
    for record in provided:
        attrs, metrics = record["attributes"], record["metrics"]
        assert attrs["method"] == "relaxation_closed_form" and attrs["r0_anchor"] == "first_valid_sample"
        assert metrics["r_dc_0_1s"]["value"] is None and metrics["r_dc_0_1s"]["reason"] == "dcir_time_not_bracketed"
        # The anchor is the tester's own step time of that sample, read from the file.
        row = int(np.flatnonzero(times == attrs["r0_anchor_sample"]["sample_test_times_s"][0])[0])
        assert attrs["r0_anchor_s"] == pytest.approx(raw["Step Time (s)"][row], abs=1e-6)
        assert 0.1 < attrs["r0_anchor_s"] < 0.101
    assert len(first) == 4  # the four discharge pulses after 120 s rests


def test_r0_is_the_measured_step_less_the_branch_charge_and_does_not_depend_on_current(provided, raw):
    volts, amps = raw["Voltage (V)"].to_numpy(), raw["Current (A)"].to_numpy()
    times = raw["Test Time (s)"].to_numpy()
    r0 = []
    for record in provided:
        attrs, metrics = record["attributes"], record["metrics"]
        sample = attrs["r0_anchor_sample"]
        row = int(np.flatnonzero(times == sample["sample_test_times_s"][0])[0])
        # the rest baseline: the rest samples in the last 2 s before the step began (or the rest's last sample)
        onset = sample["onset_time_s"]
        k = row - 1
        while k > 0 and amps[k - 1] == 0.0 and times[k - 1] >= onset - 2.0:
            k -= 1
        rest = slice(k, row)
        assert sample["baseline_samples"] == row - k and sample["baseline_rule"] == "rest_window"
        step = (volts[row] - volts[rest].mean()) / (amps[row] - amps[rest].mean())
        assert sample["uncorrected_ohm"] == pytest.approx(step, rel=1e-9)
        tau, branch = metrics["tau1"]["value"], metrics["r1"]["value"]
        assert metrics["r0"]["value"] == pytest.approx(step - branch * -np.expm1(-attrs["r0_anchor_s"] / tau), rel=1e-9)
        assert metrics["c1"]["value"] == pytest.approx(tau / branch, rel=1e-9)
        r0.append(metrics["r0"]["value"])
    # An ohmic resistance from -5 A to -12.5 A at one SOC: the four values agree within 1 %.
    assert len(r0) == 4 and max(r0) / min(r0) < 1.01

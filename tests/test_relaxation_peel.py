"""Two-window peel of long relaxations (Hentunen, Lehmuspelto and Suomela 2014): recovery from an exact Thevenin
response, what sparse logging leaves out, refusal of a branch a short pulse cannot charge, and the current before
the step."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synthetic_pulses as syn

from battery_feature_lab.analysis.relaxation_peel import current_holds, excitation
from battery_feature_lab.analysis.schema import (
    RESULTS_SCHEMA,
    SCHEMA_VERSION,
    SUMMARY_SCHEMA,
    AnalysisConfig,
)
from battery_feature_lab.analysis.summary import compile_summary
from battery_feature_lab.analysis.test_records import analyze_test_structure
from battery_feature_lab.analysis.writer import validate_payload

TRUTH = syn.TRUTH   # r0 5 mOhm; branches 3 mOhm / 15 s and 4 mOhm / 150 s; OCV 3.0 V + 1.2 V per unit SOC


def analyse(frame, **kw):
    config = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2), **kw)
    return analyze_test_structure(frame, config, cell_id="synthetic")


def peels(records):
    return [r for r in records if r["record_type"] == "response.relaxation_peel"]


def value(record, name):
    return record["metrics"][name]["value"]


def soc_steps(rest_dt_head=0.1, rest_dt=1.0, levels=3, truth=TRUTH):
    """Full cycle, then 10 % SOC steps at 0.5C, each followed by an hour's rest whose first 20 s are logged every
    ``rest_dt_head`` and the rest every ``rest_dt``: the paper's test, one direction."""

    rec = syn.Recorder(truth=truth)
    syn._base(rec)
    for _ in range(levels):
        rec.step(720, -1.0, 1.0)
        rec.step(20, 0.0, rest_dt_head)
        rec.step(3580, 0.0, rest_dt)
    return rec.frame()


def _signal(t, i):
    dt = np.diff(t, append=2 * t[-1] - t[-2])   # the last sample is held for one interval, as build_signal holds it
    return {"t": t, "i": i, "q_signed": np.cumsum(i * dt) / 3600.0}


def test_the_excitation_of_a_step_from_rest_is_the_papers_eq_22():
    t = np.arange(0.0, 400.0, 0.5)
    i = np.where((t >= 100.0) & (t < 400.0), -2.0, 0.0)
    holds = current_holds(_signal(t, i))
    for tau in (5.0, 60.0, 900.0):
        assert excitation(holds, 400.0, tau) == pytest.approx(-2.0 * (1 - np.exp(-300.0 / tau)), rel=1e-9)


def test_the_excitation_counts_the_current_before_the_step():
    """A pulse 40 s before the step, as an HPPC SOC step follows its charge pulse: superposition of the two."""

    t = np.arange(0.0, 500.0, 0.5)
    i = np.where((t >= 50.0) & (t < 60.0), 4.0, 0.0) + np.where((t >= 100.0) & (t < 500.0), -1.0, 0.0)
    holds = current_holds(_signal(t, i))
    tau = 150.0
    expected = -1.0 * (1 - np.exp(-400.0 / tau)) + 4.0 * (np.exp(-440.0 / tau) - np.exp(-450.0 / tau))
    assert excitation(holds, 500.0, tau) == pytest.approx(expected, rel=1e-9)


@pytest.fixture(scope="module")
def dense():
    return peels(analyse(soc_steps()))


def test_a_densely_logged_rest_gives_the_ocv_r0_and_both_branches(dense):
    steps = [r for r in dense if r["attributes"]["step"]["duration_s"] == pytest.approx(720.0)]
    assert len(steps) == 3
    for record in steps:
        assert record["attributes"]["determined"] == ["branch1", "branch2", "ocv", "r0"]
        soc = record["attributes"]["soc_after_step"]
        assert value(record, "ocv") == pytest.approx(TRUTH["ocv0"] + TRUTH["ocv_slope"] * soc, abs=1e-6)
        assert value(record, "r0") == pytest.approx(TRUTH["r0"], rel=1e-4)
        assert value(record, "r1") == pytest.approx(TRUTH["r"][0], rel=1e-3)
        assert value(record, "tau1") == pytest.approx(TRUTH["tau"][0], rel=1e-3)
        assert value(record, "r2") == pytest.approx(TRUTH["r"][1], rel=1e-3)
        assert value(record, "tau2") == pytest.approx(TRUTH["tau"][1], rel=1e-3)
        assert value(record, "c2") == pytest.approx(TRUTH["tau"][1] / TRUTH["r"][1], rel=2e-3)
        assert record["method"]["references"][0].endswith("10.1109/TEC.2014.2318205")
        assert "rest_end_drift_exceeds_fitted_branches" not in record["quality"]["flags"]


def test_a_process_slower_than_the_rest_is_flagged():
    """A third branch of 5000 s is still relaxing when an hour's rest ends: the rest moves faster at its end than the
    two fitted branches predict, so its last sample is short of the OCV and the record says so. After the full charge
    that branch still falls from the charge when the first SOC step's rest ends; the voltage then crosses its last
    sample inside the late window, and no slow branch is read at all."""

    truth = {**TRUTH, "r": (0.003, 0.004, 0.03), "tau": (15.0, 150.0, 5000.0)}
    records = [r for r in peels(analyse(soc_steps(truth=truth)))
               if r["attributes"]["step"]["duration_s"] == pytest.approx(720.0)]
    read = [r for r in records if r["attributes"]["fitted_end_drift_v_per_h"] is not None]
    assert len(records) == 3 and len(read) == 2
    for record in read:
        attrs = record["attributes"]
        assert abs(attrs["rest_end_drift_v_per_h"]) > 2 * abs(attrs["fitted_end_drift_v_per_h"])
        assert "rest_end_drift_exceeds_fitted_branches" in record["quality"]["flags"]
    first = next(r for r in records if r not in read)
    assert first["attributes"]["parameter_status"]["branch2"] == "not_computable"
    assert first["metrics"]["r2"]["value"] is None


def test_a_rest_logged_once_a_minute_gives_the_ocv_and_the_slow_branch_only():
    """LG HG2 HPPC files log their long rests every 60 s: no sample falls in the early window."""

    records = [r for r in peels(analyse(soc_steps(rest_dt_head=20.0, rest_dt=60.0)))
               if r["attributes"]["step"]["duration_s"] == pytest.approx(720.0)]
    assert records
    for record in records:
        attrs = record["attributes"]
        assert attrs["window_samples"]["branch1"] < 2
        assert attrs["parameter_status"]["branch1"] == "not_computable"
        assert record["metrics"]["r1"]["value"] is None
        assert "fewer_than_two_samples_in_window" in record["metrics"]["r1"]["reason"]
        assert value(record, "r2") == pytest.approx(TRUTH["r"][1], rel=0.01)
        assert value(record, "tau2") == pytest.approx(TRUTH["tau"][1], rel=0.01)
        assert record["metrics"]["r0"]["value"] is None
        assert "fast_branch_unobserved" in record["quality"]["flags"]


def test_a_short_pulse_with_a_long_rest_does_not_identify_a_slow_branch():
    """A 10 s pulse charges a 570 s branch (the paper's mean slow time constant) to 1.7 %: the branch is refused and
    no value of it is stored, however long and clean the rest."""

    truth = {**TRUTH, "tau": (15.0, 570.0)}
    rec = syn.Recorder(truth=truth)
    syn._base(rec)
    for _ in range(3):
        rec.step(10, -4.0, 0.1)
        rec.step(20, 0.0, 0.1)
        rec.step(5000, 0.0, 1.0)
    records = [r for r in peels(analyse(rec.frame())) if r["attributes"]["step"]["duration_s"] == pytest.approx(10.0)]
    assert records
    for record in records:
        attrs = record["attributes"]
        assert attrs["excitation_fraction"]["branch2"] == pytest.approx(1 - np.exp(-10.0 / 570.0), rel=0.05)
        assert attrs["parameter_status"]["branch2"] == "not_determined"
        assert "branch2:branch_excitation_below_min" in attrs["not_provided_reasons"]
        for name in ("r2", "tau2", "c2"):
            assert record["metrics"][name]["value"] is None


def test_the_current_before_the_step_is_counted_and_reported():
    """A discharge pulse 20 s before the step charges the slow branch too: eq. 22 alone would credit the step with
    that charge. The integral of the measured current does not."""

    rec = syn.Recorder()
    syn._base(rec)
    for _ in range(3):
        rec.step(120, -2.0, 0.5)
        rec.step(20, 0.0, 0.5)
        rec.step(300, -1.0, 0.5)
        rec.step(3600, 0.0, 0.5)
    records = [r for r in peels(analyse(rec.frame())) if r["attributes"]["step"]["duration_s"] == pytest.approx(300.0)]
    assert records
    for record in records:
        assert record["attributes"]["history_share"]["branch2"] > 0.1
        assert "excitation_includes_earlier_current" in record["quality"]["flags"]
        assert value(record, "r2") == pytest.approx(TRUTH["r"][1], rel=2e-3)
        assert value(record, "r1") == pytest.approx(TRUTH["r"][0], rel=2e-3)


def test_records_and_summary_validate_against_the_schemas(dense):
    records = analyse(soc_steps())
    summary_record = next(r for r in records if r["record_type"] == "response.relaxation_peel_summary")
    assert summary_record["attributes"]["relaxations"] == len(dense)
    assert summary_record["attributes"]["branch2_determined"] == len(dense)
    payload = {
        "schema_version": SCHEMA_VERSION, "run_id": "test-run", "cell_id": "synthetic",
        "source": {}, "configuration": {}, "records": records,
    }
    errors = [e for e in validate_payload(payload, RESULTS_SCHEMA) if "source" not in e and "configuration" not in e]
    assert errors == []
    summary = compile_summary(records, run_id="test-run", cell_id="synthetic")
    assert validate_payload(summary, SUMMARY_SCHEMA) == []


def test_off_writes_no_peel_records():
    assert not peels(analyse(soc_steps(levels=1), ecm_fit="off"))


def test_the_windows_must_be_ordered():
    with pytest.raises(ValueError, match="relaxation_peel windows must be ordered"):
        AnalysisConfig(analysis_policy={"relaxation_peel_slow_window_start_s": 5.0})
    with pytest.raises(ValueError, match="relaxation_peel windows must be ordered"):
        AnalysisConfig(analysis_policy={"relaxation_peel_min_rest_s": 300.0})

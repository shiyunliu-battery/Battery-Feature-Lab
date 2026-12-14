"""Public programme identification and evidence boundaries."""

import numpy as np
import polars as pl
import pytest

import bfl
from battery_feature_lab.identification import step_clock_duration as _step_clock


def test_the_step_clock_is_read_only_where_it_runs_with_the_test_clock():
    time = np.array([0.0, 1.0, 61.0, 121.0, 901.0, 902.0])
    step = np.array([0.0, 1.0, 60.0, 120.0, 900.0, 0.0])
    assert _step_clock(step, time, 2, 5) == 900.0  # first logged sample 60 s into the rest
    assert (
        _step_clock(step + 5000, time, 2, 5) is None
    )  # a cumulative clock: more time than has passed
    assert _step_clock(step, time, 2, 3) == 60.0  # one sample: how far into the step it was taken
    assert _step_clock(None, time, 2, 5) is None


def frame(currents, **columns):
    n = len(currents)
    return pl.DataFrame(
        {"test_time_s": list(range(n)), "current_a": currents, "voltage_v": [3.6] * n, **columns}
    )


def test_step_precedence_and_cccv_with_row_and_record_ranges():
    data = frame(
        [1.0, 1.0, 1.0, 1.0, 0.5, 0.2, 0.0, 0.0, -1.0, -1.0],
        voltage_v=[3.3, 3.5, 3.8, 4.2, 4.2, 4.2, 4.1, 4.0, 3.8, 3.7],
        step_index=[1] * 6 + [2] * 2 + [1] * 2,
        cycle_index=[1] * 8 + [2] * 2,
        record_index=list(range(101, 111)),
        **{"raw:Md": ["X"] * 10},
    )
    found = bfl.identify(data)
    assert found.basis == {"method": "step column", "column": "step_index with cycle_index"}
    charge, rest, discharge = found.segments
    assert charge.control == "CC-CV" and charge.voltage_V == 4.2
    assert charge.as_json()["rows"] == [0, 5] and charge.records == (101, 106)
    assert rest.mode == "rest" and discharge.current_A == -1
    assert discharge.cycle == 2 and discharge.charge_Ah == pytest.approx(-1 / 3600)
    assert rest.timed(0) and not discharge.timed(1)


def test_label_fallback_and_member_channels_preserve_the_source():
    data = frame(
        [1.0, 1.0, 1.0, 1.0],
        step_index=[1, None, 2, 2],
        cell=[3.0, 4.0, 3.9, 3.8],
        **{"raw:Md": ["C", "C", "V", "V"]},
    )
    result = bfl.identify(data, members={"pack": {"C1": "cell"}})
    assert result.basis["method"] == "step label"
    assert [s.label for s in result.segments] == ["C", "V"]
    assert result.segments[0].members["pack"]["C1"] == (4.0, 3.0, 4.0)


def test_nullable_record_bounds_keep_rows_and_exact_known_ids():
    start = 2**53 + 1
    data = frame(
        [1.0, 1.0, 0.0, 0.0, -1.0, -1.0],
        record_index=[None, 1, start, start + 1, 4, None],
        step_index=[1, 1, 2, 2, 3, 3],
    )
    segments = bfl.identify(data).segments
    assert [s.records for s in segments] == [None, (start, start + 1), None]
    assert [s.as_json()["rows"] for s in segments] == [[0, 1], [2, 3], [4, 5]]


def test_nonfinite_indices_use_the_same_fallback_as_missing_indices():
    data = frame(
        [1.0, 1.0, 0.0, 0.0],
        step_index=[1.0, float("nan"), 2.0, 2.0],
        cycle_index=[1.0, float("inf"), 1.0, 1.0],
        record_index=[1.0, float("nan"), 3.0, 4.0],
        **{"raw:Md": ["C", "C", "R", "R"]},
    )
    found = bfl.identify(data)
    assert found.basis["method"] == "step label"
    assert [s.records for s in found.segments] == [None, (3, 4)]
    numbered = bfl.identify(data.with_columns(pl.Series("step_index", [1, 1, 2, 2])))
    assert numbered.basis["column"] == "step_index"
    assert [s.step for s in numbered.segments] == [1, 2]


def test_unknown_is_not_rest_and_integrals_do_not_bridge_a_missing_row():
    result = bfl.identify(frame([0.0, 0.0, None, None, 1.0, 1.0]))
    assert [s.mode for s in result.segments] == ["rest", "unknown", "charge"]
    assert result.segments[1].charge_Ah is None
    step = bfl.identify(frame([1.0, 1.0, None, 1.0, 1.0], step_index=[9] * 5)).segments[0]
    assert step.charge_Ah == pytest.approx(2 / 3600)
    assert step.uncovered_s == 2 and step.missing_current_rows == 1


def test_current_only_blocks_and_detector_evidence():
    result = bfl.identify(frame([-2.0, 2.0] * 12))
    assert result.basis["dynamic_blocks_joined"] == 1
    assert result.segments[0].mode == "dynamic"
    found = bfl.detect_tests(
        result.segments, detectors={"drive": {"kind": "dynamic", "min_duration_s": 20}}
    )
    assert found[0]["evidence"]["direction_changes"] == 23


def test_repeated_pulse_with_one_early_cut_and_no_protocol_claim():
    steps = [
        {"mode": "discharge", "control": "CC", "step": 4, "v_end": v, "step_time_s": t}
        for v, t in [(3.8, 5.0), (3.7, 5.0), (3.6, 5.0), (3.1, 2.0)]
    ]
    (pulse,) = bfl.identify_steps(steps)
    assert (pulse.kind, pulse.occurrences, pulse.ending) == ("pulse_discharge", 4, ("time", 5.0))
    rules = {key: {"kind": "bfl-test-structure"} for key in ("hppc", "gitt")}
    segments = bfl.identify(frame([-1.0] * 5)).segments
    assert bfl.detect_tests(segments, detectors=rules) == []
    assert bfl.test_structure([]) is None
    records = [
        {"record_type": "operation.soc_basis"},
        {
            "record_type": "operation.pulse_block",
            "attributes": {"kind": "simple"},
            "record_id": "p",
        },
        {"record_type": "operation.gitt", "record_id": "g"},
    ]
    blocks = bfl.test_structure(records)
    assert blocks["hppc"] == []
    assert bfl.detect_tests(segments, detectors=rules, structure_records=blocks) == [
        {"type": "gitt", "detector": "bfl-test-structure", "evidence": {"records": ["g"]}}
    ]


def test_joined_cc_cv_keeps_the_complete_interval():
    segments = [
        {"mode": "charge", "control": "CC", "rows": [0, 8], "duration_s": 9},
        {"mode": "charge", "control": "CV", "rows": [9, 10], "duration_s": 2, "v_end": 4.2},
    ]
    (step,) = bfl.identify_steps(segments)
    assert (step.kind, step.samples, step.elapsed_s) == ("cccv_charge", 11, 11)
    assert segments[0]["rows"] == [0, 8]


def test_invalid_clocks_inputs_and_settings():
    with pytest.raises(ValueError, match="nondecreasing"):
        bfl.identify(frame([1.0, 1.0], test_time_s=[4, 3]))
    with pytest.raises(ValueError, match="voltage_v"):
        bfl.identify(frame([1.0]).drop("voltage_v"))
    with pytest.raises(ValueError, match="rest_threshold_A"):
        bfl.IdentificationSettings(rest_threshold_A=float("nan"))


def test_full_analysis_exposes_the_same_optional_view_without_changing_evidence(
    vendor_csv, tmp_path
):
    settings = bfl.IdentificationSettings(rest_threshold_A=0.001)
    plain = bfl.analyze(vendor_csv, tmp_path / "plain")
    full = bfl.analyze(vendor_csv, tmp_path / "with", programme_settings=settings)
    assert plain.programme is None and len(full.files) == len(plain.files) == 6
    assert plain.analysis_evidence_path.read_bytes() == full.analysis_evidence_path.read_bytes()
    import bds

    standalone = bfl.identify(bds.read_with_report(vendor_csv, keep_raw=True)[0], settings)
    assert [s.as_json() for s in full.programme.segments] == [
        s.as_json() for s in standalone.segments
    ]

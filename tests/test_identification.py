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


def test_repeated_pulse_pairs_preserve_tapers_levels_and_soc_changes():
    def segment(number, current, seconds, voltage, control="CC"):
        return {
            "step": number,
            "mode": "charge" if current > 0 else "discharge" if current else "rest",
            "control": control,
            "current_A": current,
            "v_end": voltage,
            "rows": [0, 8],
            "step_time_s": seconds,
        }

    rows = []
    for i, amps in enumerate([4.0, 4.01, 8.0, 8.01]):
        v = 4.1 - i * 0.12
        rest = segment(30, 0, 40, v, "rest")
        rows.extend(
            [
                rest,
                segment(31, -amps, 5, v),
                rest,
                segment(42, 1 if i else 0.25, 5, v, "CC" if i else "CV"),
                rest,
                segment(55, -1, 140 + i, v),
            ]
        )
    steps = {step.number: step for step in bfl.identify_steps(rows)}
    assert steps[31].segment == {}
    assert [(v.kind, v.ordinals) for v in steps[31].variants] == [
        ("pulse_discharge", (1, 2)),
        ("pulse_discharge", (3, 4)),
    ]
    assert steps[42].kind == "pulse_charge"
    assert [(v.segment["control"], v.ordinals) for v in steps[42].variants] == [
        ("CV", (1,)),
        ("CC", (2, 3, 4)),
    ]
    assert steps[55].kind == "partial_discharge" and steps[55].soc_adjustment


def test_opposite_directions_under_the_same_number_are_separate_proposals():
    data = frame([1.0] * 4 + [0.0] * 4 + [-1.0] * 4, step_index=[72] * 4 + [73] * 4 + [72] * 4)
    step = bfl.identify_steps([s.as_json() for s in bfl.identify(data).segments])[0]
    assert step.kind == "other" and step.segment == {}
    assert [v.segment["mode"] for v in step.variants] == ["charge", "discharge"]


def test_different_timers_at_one_current_are_separate():
    rows = [{"mode": "rest", "step": 81, "duration_s": 90}]
    for i, seconds in enumerate((5, 15, 5, 15)):
        rows.extend(
            [
                {
                    "mode": "discharge",
                    "step": 82,
                    "control": "CC",
                    "current_A": -2,
                    "step_time_s": seconds,
                    "v_end": 4 - i * 0.1,
                    "rows": [0, 4],
                },
                rows[0],
            ]
        )
    _, step = bfl.identify_steps(rows)
    assert [(v.ordinals, v.ending) for v in step.variants] == [
        ((1, 3), ("time", 5)),
        ((2, 4), ("time", 15)),
    ]


def _sparse(step_currents, step_times):
    """Rests logged every 5 s around one step logged at the given times (Battery-Context #144: an Arbin
    schedule logs a C/24 discharge every 90 s in a file logged every 5 s elsewhere)."""
    before = np.arange(0.0, 1500.0, 5.0)
    start = before[-1] + 5.0
    during = start + np.asarray(step_times, dtype=float)
    after = during[-1] + 5.0 + np.arange(0.0, 1500.0, 5.0)
    n0, n1, n2 = before.size, during.size, after.size
    return pl.DataFrame({
        "test_time_s": np.concatenate([before, during, after]),
        "current_a": [0.0] * n0 + list(step_currents) + [0.0] * n2,
        "voltage_v": [3.6] * (n0 + n1 + n2),
        "step_index": [1] * n0 + [2] * n1 + [3] * n2,
    })


def test_a_sparsely_logged_step_is_integrated_at_its_own_logging_interval():
    times = np.arange(0.0, 100 * 90.0, 90.0)  # 100 samples, 90 s apart, in a file whose median interval is 5 s
    step = bfl.identify(_sparse([-0.124] * 100, times)).segments[1]
    assert step.mode == "discharge" and step.uncovered_s is None
    assert step.charge_Ah == pytest.approx(-0.124 * 99 * 90 / 3600)
    # a real outage inside it is still a gap: never bridged because the step is sparse
    outage = np.concatenate([times[:50], times[50:] + 3600.0])
    step = bfl.identify(_sparse([-0.124] * 100, outage)).segments[1]
    assert step.uncovered_s == pytest.approx(3690.0)
    assert step.charge_Ah == pytest.approx(-0.124 * 98 * 90 / 3600)
    # a sparsely logged rest is a covered zero, not a gap
    rest = bfl.identify(_sparse([0.0] * 100, times)).segments
    assert all(s.uncovered_s is None for s in rest)


def test_a_fast_step_in_a_slower_file_still_reports_an_outage():
    times = np.arange(100) / 10
    times[50:] += 20
    step = bfl.identify(_sparse([-1.0] * 100, times)).segments[1]
    assert step.uncovered_s == pytest.approx(20.1)
    assert step.charge_Ah == pytest.approx(-9.8 / 3600)


def test_too_few_intervals_never_set_their_own_logging_interval():
    """A step of three samples, 1000 s apart: two intervals cannot show a cadence, so they stay gaps, and a step
    with nothing integrated has an unknown charge, not a measured zero."""
    step = bfl.identify(_sparse([-0.124] * 3, [0.0, 1000.0, 2000.0])).segments[1]
    assert step.charge_Ah is None and step.energy_Wh is None and step.uncovered_s == 2000.0
    # one sample, and samples that share one time stamp, are still a covered zero
    one = bfl.identify(_sparse([-0.124], [0.0])).segments[1]
    assert one.charge_Ah == 0.0 and one.uncovered_s is None
    same = bfl.identify(_sparse([-0.124] * 3, [0.0, 0.0, 0.0])).segments[1]
    assert same.charge_Ah == 0.0 and same.uncovered_s is None


def test_an_incomplete_integral_cannot_prove_a_small_discharge():
    """The full-discharge test compares the charge with the nominal capacity only when the charge is complete or
    already large enough; else the voltage window decides, as it does without a nominal capacity."""
    from dataclasses import replace

    from battery_feature_lab.detection import _full

    seg = bfl.identify(frame([-1.0] * 10, voltage_v=list(np.linspace(4.2, 2.5, 10)), step_index=[1] * 10)).segments[0]
    window = (2.5, 4.2)
    assert not _full(replace(seg, charge_Ah=-0.1, uncovered_s=None), window, 3.0, 0.7)  # complete and small
    assert _full(replace(seg, charge_Ah=-0.1, uncovered_s=97180.4), window, 3.0, 0.7)  # incomplete: the window decides
    assert _full(replace(seg, charge_Ah=None, uncovered_s=97180.4), window, 3.0, 0.7)
    assert not _full(replace(seg, charge_Ah=-0.1, uncovered_s=97180.4, v_min=3.9), window, 3.0, 0.7)
    assert _full(replace(seg, charge_Ah=-2.5, uncovered_s=60.0), window, 3.0, 0.7)  # large enough even with a gap


def _brief(step, current, samples, elapsed, mode=None):
    return {"step": step, "mode": mode or ("rest" if current == 0 else "discharge" if current < 0 else "charge"),
            "control": "rest" if current == 0 else "CC", "current_A": current, "rows": [0, samples - 1],
            "step_time_s": elapsed, "duration_s": elapsed, "v_end": 3.6}


def test_a_short_step_whose_current_stands_apart_from_its_neighbours_is_not_a_transition():
    """CVUT 0001 (Battery-Context #143): two samples at -199.9752 A, 0.1 s into step 2, between two rests. The step
    reached a current of its own, so it is a discharge, not the instrument passing to the next step."""
    rows = [_brief(1, 0.0, 31, 30.0), _brief(2, -199.9752, 2, 0.1), _brief(5, 0.0, 300, 30.0)]
    steps = {s.number: s for s in bfl.identify_steps(rows)}
    assert steps[2].kind != "transition" and steps[2].segment["current_A"] == -199.9752
    assert steps[2].kind == "partial_discharge" and steps[2].initial_discharge  # no charge before it: from the state it was in
    # With no usable neighbouring current, duration alone cannot justify merging.
    unknown = [_brief(1, 0, 31, 30, "unknown"), rows[1], _brief(5, 0, 300, 30, "dynamic")]
    assert next(s for s in bfl.identify_steps(unknown) if s.number == 2).kind != "transition"
    # one sample is still a discharge of its own
    rows[1] = _brief(2, -199.9752, 1, 0.1)
    assert {s.number: s for s in bfl.identify_steps(rows)}[2].kind != "transition"


def test_a_short_step_near_zero_or_at_the_next_steps_current_is_still_a_transition():
    """The Arbin hand-over: one sample 0.12 s into a step of its own at -3 mA before a 0.5 A discharge; and a
    first sample of the next step's current logged under a step number of its own."""
    near_zero = [_brief(1, 0.0, 180, 1800.0), _brief(2, -0.003, 1, 0.12), _brief(3, -0.5, 300, 3600.0),
                 _brief(4, 0.0, 60, 3600.0)]
    assert {s.number: s for s in bfl.identify_steps(near_zero)}[2].kind == "transition"
    leading = [_brief(1, 0.0, 180, 1800.0), _brief(2, -0.5, 1, 0.2), _brief(3, -0.5, 300, 3600.0),
               _brief(4, 0.0, 60, 3600.0)]
    assert {s.number: s for s in bfl.identify_steps(leading)}[2].kind == "transition"
    # HG2 RPT0: a CV charge tapers to its 0.05 A cut-off; one sample 1.3 ms into step 3 at 0.046 A, then a rest
    cv = {**_brief(2, 0.0, 71, 350.8, mode="charge"), "control": "CV", "current_A": None, "end_current_A": 0.0499809}
    tail = [_brief(1, 0.0, 240, 7200.0), cv, _brief(3, 0.04616547, 1, 0.0013), _brief(4, 0.0, 61, 1800.0)]
    assert {s.number: s for s in bfl.identify_steps(tail)}[3].kind == "transition"


def test_a_zero_current_sample_is_a_hand_over_whatever_its_neighbours():
    """A one-sample step at 0 A before a discharge, first in the file (no step before it to compare), or between two
    discharges, is the instrument passing between steps, as Battery Context's draft expects."""
    first = [_brief(12, 0.0, 1, 0.17), _brief(14, -2.5, 6, 5.0), _brief(15, 0.0, 1, 0.0)]
    assert {s.number: s for s in bfl.identify_steps(first)}[12].kind == "transition"
    between = [_brief(1, -2.5, 6, 5.0), _brief(2, 0.0, 1, 0.2), _brief(3, -2.5, 6, 5.0), _brief(4, 0.0, 60, 600.0)]
    assert {s.number: s for s in bfl.identify_steps(between)}[2].kind == "transition"


def _discharges(charge_end, discharge_end, control="CC"):
    rows = [
        {"step": 1, "mode": "charge", "control": "CC-CV", "current_A": 1.0, "step_end": charge_end},
        {"step": 2, "mode": "rest", "control": "rest", "step_end": "time"},
        {"step": 3, "mode": "discharge", "control": control, "current_A": -0.2, "step_end": discharge_end},
    ]
    return bfl.identify_steps([dict(r, duration_s=3600.0, rows=[0, 99]) for r in rows])[-1].kind


def test_the_testers_reason_tells_a_partial_discharge_from_a_full_one():
    assert _discharges("current", "voltage") == "cc_discharge"
    assert _discharges(None, None) == "cc_discharge"  # not recorded: as before
    assert _discharges("current", "function") == "partial_discharge"
    assert _discharges("capacity", "voltage") == "partial_discharge"
    assert _discharges("function", "current", "CC-CV") == "partial_discharge"
    assert _discharges("current", "error") == "partial_discharge"


def test_a_short_taper_the_tester_states_is_cc_cv_and_the_step_facts_are_kept():
    currents = [-1.0] * 99 + [-0.05]
    ends = [None] * 99 + ["current"]
    data = frame(currents, step_index=[6] * 100, loop_index=[3] * 100, step_end=ends)
    assert bfl.identify(data).segments[0].control == "CC"
    stated = data.with_columns(pl.lit("CC-CV Discharge").alias("step_label"))
    found = bfl.identify(stated).segments[0]
    assert (found.control, found.end_current_A, found.loop, found.step_end) == ("CC-CV", -0.05, 3, "current")


def steady(*parts, dt=1.0):
    """Rows of (current, seconds) parts, one every dt seconds."""
    currents = [amps for amps, seconds in parts for _ in range(round(seconds / dt))]
    return frame(currents, test_time_s=[round(i * dt, 6) for i in range(len(currents))])


def phases_of(data, threshold):
    """The phases an analysis cuts, and those the steps are drafted from, each with its rows."""
    from battery_feature_lab.analysis.operation import _phase_segments
    from battery_feature_lab.programme import _phases

    analysed = [(p["phase"], p["start"], p["end"] - 1)
                for p in _phase_segments(data.with_row_index("_source_row"), threshold)]
    drafted = [(p["mode"], *p["rows"]) for p in _phases([s.as_json() for s in bfl.identify(data).segments])]
    return analysed, drafted


def test_a_square_wave_without_step_numbers_is_one_phase():
    # bdc_000100: 3.75 A out and in, every half second for 8 h, was cut into 345,622 phases
    data = steady((0.0, 90), *[(-3.75, 2), (3.75, 2)] * 20, (0.0, 90))
    analysed, drafted = phases_of(data, bfl.identify(data).rest_threshold_A)
    assert [p for p, *_ in analysed] == ["rest", "dynamic", "rest"]
    assert analysed == drafted
    # a threshold below the noise in a rest keeps its cuts, but makes no dynamic block of them
    noisy = frame([0.0] * 50 + [1e-3, -1e-3] * 20 + [-2.0] * 50)
    assert "dynamic" not in {p for p, *_ in phases_of(noisy, 1e-4)[0]}


def test_pulses_and_their_rests_are_not_one_block():
    # bdc_000078: pulses of an HPPC test, joined into a 160 s "rest"
    pulse = [(-187.5, 30), (0.0, 40), (125.0, 10), (0.0, 50)]
    data = steady((0.0, 90), *pulse * 4, (-41.7, 90))
    found = bfl.identify(data)
    assert "dynamic_blocks_joined" not in found.basis
    assert [s.mode for s in found.segments[1:5]] == ["discharge", "rest", "charge", "rest"]
    analysed, drafted = phases_of(data, found.rest_threshold_A)
    assert analysed == drafted and len(analysed) == 18


def test_a_dynamic_block_does_not_continue_over_a_time_without_records():
    data = frame([-3.0, 3.0] * 20 + [-6.0, 6.0] * 20)
    late = data.with_columns(pl.when(pl.int_range(pl.len()) < 40).then(pl.col("test_time_s"))
                             .otherwise(pl.col("test_time_s") + 28_800).alias("test_time_s"))
    assert [s.mode for s in bfl.identify(data).segments] == ["dynamic"]
    found = bfl.identify(late)
    assert [(s.mode, s.first_row, s.last_row) for s in found.segments] == [("dynamic", 0, 39), ("dynamic", 40, 79)]
    analysed, drafted = phases_of(late, found.rest_threshold_A)
    assert analysed == drafted == [("dynamic", 0, 39), ("dynamic", 40, 79)]


def test_one_noisy_row_does_not_end_a_rest():
    data = steady((-5.0, 90), (0.0, 90), (0.1, 1), (0.0, 90), (-5.0, 90))
    found = bfl.identify(data)
    assert [s.mode for s in found.segments] == ["discharge", "rest", "discharge"]
    analysed, drafted = phases_of(data, found.rest_threshold_A)
    assert analysed == drafted
    # a report can round the threshold: 0.375156 for 0.37515600585937503 (bdc_000078)
    assert phases_of(data, found.rest_threshold_A * (1 - 1e-6))[0] == drafted


def test_overshoot_without_step_numbers_is_no_step():
    # 1 kHz records of a power supply: a ramp row, the pulse, and 20 ms of overshoot the other way
    parts = [(0.0, 2.0), (-94.0, 0.001), (-187.5, 1.5), (-84.0, 0.001), (1.2, 0.02), (0.0, 2.0),
             (0.5, 0.005), (0.0, 0.007), (-187.5, 1.5), (0.0, 2.0)]
    steps = bfl.identify_steps([s.as_json() for s in bfl.identify(steady(*parts, dt=0.001)).segments])
    assert [s.kind for s in steps] == ["rest", "cc_discharge", "transition", "rest", "transition", "transition",
                                       "cc_discharge", "rest"]
    assert steps[1].segment["current_A"] == -187.5
    # between two rests the same current is a step of its own
    alone = bfl.identify_steps([s.as_json() for s in bfl.identify(steady((0.0, 2.0), (1.2, 0.02), (0.0, 2.0), dt=0.001)).segments])
    assert [s.kind for s in alone][1] != "transition"


def test_a_numbered_step_reports_the_parts_its_current_falls_into():
    # bdc_000398: a charge that stopped for a second and went on under the same step number
    data = frame([0.0] * 3 + [50.0] * 6 + [0.0] * 3 + [50.0] * 8 + [0.0] * 4, step_index=[1] * 3 + [2] * 17 + [3] * 4)
    found = bfl.identify(data)
    assert [(s.step, s.mode) for s in found.segments] == [(1, "rest"), (2, "charge"), (3, "rest")]
    assert [s.phases for s in found.segments[::2]] == [None, None]
    parts = found.segments[1].as_json()["phases"]
    assert [(p["mode"], p["rows"], p["step"]) for p in parts] == [
        ("charge", [3, 8], 2), ("rest", [9, 11], 2), ("charge", [12, 19], 2)]
    assert parts[0]["median_current_A"] == 50.0 and parts[0]["median_interval_s"] == 1.0
    from battery_feature_lab.analysis.operation import _phase_segments

    assert [(p["phase"], p["start"]) for p in _phase_segments(data.with_row_index("_source_row"), found.rest_threshold_A)] == [
        ("rest", 0), ("charge", 3), ("rest", 9), ("charge", 12), ("rest", 20)]
    # the last row of a file ends where it was recorded, as in an analysis (bdc_000083)
    last = bfl.identify(frame([0.0] * 3 + [-7.2] * 6 + [0.0], step_index=[1] * 3 + [2] * 7)).segments[1].phases[-1]
    assert (last.mode, last.first_row, last.duration_s) == ("rest", 9, 0.0)
    # a drive cycle under one step number stays whole
    assert bfl.identify(frame([-2.0, 2.0] * 12, step_index=[4] * 24)).segments[0].phases is None

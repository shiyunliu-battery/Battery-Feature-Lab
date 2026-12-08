"""The PyBOP alternative (``ecm_fit="pybop"``): recovery on exact synthetic data, honest refusal, schema-valid records.

The main closed-form method is tested in ``test_ecm_closed_form.py``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("pybop", reason="the ecm extra is not installed")

sys.path.insert(0, str(Path(__file__).parent))

import synthetic_pulses as syn

from battery_feature_lab.analysis.schema import (
    RESULTS_SCHEMA,
    SCHEMA_VERSION,
    SUMMARY_SCHEMA,
    AnalysisConfig,
)
from battery_feature_lab.analysis.summary import compile_summary
from battery_feature_lab.analysis.test_records import analyze_test_structure
from battery_feature_lab.analysis.writer import validate_payload

CONFIG = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2), ecm_fit="pybop")
PARAMETERS = {1: ("r0", "r1", "tau1"), 2: ("r0", "r1", "tau1", "r2", "tau2")}


@pytest.fixture(scope="module")
def records():
    """Three independent OCV points and both long and short pre-pulse rests."""

    frame = syn.hppc_file(pulse_s=10.0, rest_between_s=40.0, soc_levels=3, dt_pulse=0.5)
    return analyze_test_structure(frame, CONFIG, cell_id="synthetic")


def fits(records):
    return {r["record_id"].split("response.ecm_fit:")[1]: r for r in records if r["record_type"] == "response.ecm_fit"}


def test_the_method_and_the_reason_for_using_it_are_recorded(records):
    for record in fits(records).values():
        assert record["attributes"]["method"] == "pybop_thevenin"
        assert record["attributes"]["fallback_reason"] == "pybop_requested"
        assert record["method"]["provider"] == "PyBOP"


def test_every_unit_reports_both_orders(records):
    found = fits(records)
    assert found, "no ecm_fit records"
    units = {key.split(":")[0] for key in found}
    for unit in units:
        assert {f"{unit}:o1", f"{unit}:o2"} <= set(found)


def test_first_order_recovers_the_ohmic_resistance_after_a_long_rest(records):
    first = [r for r in fits(records).values() if r["attributes"]["order"] == 1 and r["attributes"]["provided"]]
    assert first, [
        (r["record_id"], r["attributes"]["not_provided_reasons"])
        for r in fits(records).values() if r["attributes"]["order"] == 1
    ]
    r0 = first[0]["metrics"]["r0"]
    assert r0["status"] == "ok"
    assert r0["value"] == pytest.approx(syn.TRUTH["r0"], rel=0.05)


def test_an_order_that_is_not_provided_stores_no_fitted_value_and_says_why(records):
    refused = [r for r in fits(records).values() if not r["attributes"]["provided"]]
    assert refused, "the short-rest pulses must be refused"
    for record in refused:
        assert record["attributes"]["not_provided_reasons"], record["record_id"]
        for name in PARAMETERS[record["attributes"]["order"]]:
            entry = record["metrics"][name]
            assert entry["value"] is None, f"{record['record_id']} stored a value for {name}"
            assert entry["status"] == "not_computable"
        assert not any(key in record["attributes"] for key in ("r0", "r1", "tau1", "parameters"))


def test_a_short_rest_is_named_as_the_reason(records):
    reasons = {
        reason
        for r in fits(records).values()
        if not r["attributes"]["provided"]
        for reason in r["attributes"]["not_provided_reasons"]
    }
    assert any(reason.endswith("rest_before_shorter_than_3_tau") for reason in reasons)


def test_second_order_is_not_provided_when_the_data_do_not_need_it(records):
    """A 10 s window cannot separate a 150 s branch: the second order must not be offered as better."""

    second = [r for r in fits(records).values() if r["attributes"]["order"] == 2]
    assert second
    assert not any(r["attributes"]["provided"] for r in second)


def test_records_and_summary_validate_against_the_schemas(records):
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
    assert any(item.get("record_type") == "response.ecm_summary" for item in summary["dimensions"]["response"])


def test_fits_can_be_switched_off():
    frame = syn.hppc_file(pulse_s=10.0, soc_levels=1)
    config = AnalysisConfig(rest_current_threshold_a=1e-3, voltage_limits_v=(3.0, 4.2), ecm_fit="off")
    off = analyze_test_structure(frame, config, cell_id="synthetic")
    assert not [r for r in off if r["record_type"] == "response.ecm_fit"]

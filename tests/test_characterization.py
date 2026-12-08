"""Tests for short-window operating and electrochemical summaries."""

from __future__ import annotations

import polars as pl
import pytest

from battery_feature_lab.analysis.characterization import (
    analyze_directional_energy,
    analyze_relaxation_summary,
)
from battery_feature_lab.analysis.schema import AnalysisConfig, make_record, metric


def test_directional_energy_uses_balanced_previous_zoh_window() -> None:
    frame = pl.DataFrame(
        {
            "_source_row": [10, 11, 12, 13, 14, 15],
            "test_time_s": [0.0, 1.0, 3.0, 4.0, 6.0, 7.0],
            "current_a": [1.0, 1.0, 0.0, -1.0, -1.0, 0.0],
            "voltage_v": [4.0, 4.0, 3.5, 3.0, 3.0, 3.5],
        }
    )

    record = analyze_directional_energy(
        frame,
        config=AnalysisConfig(),
        cell_id="cell",
        cycle_id=None,
    )

    values = {name: item["value"] for name, item in record["metrics"].items()}
    assert values["charge_throughput"] == pytest.approx(3.0 / 3600.0)
    assert values["discharge_throughput"] == pytest.approx(3.0 / 3600.0)
    assert values["charge_mean_voltage"] == pytest.approx(4.0)
    assert values["discharge_mean_voltage"] == pytest.approx(3.0)
    assert values["directional_mean_voltage_gap"] == pytest.approx(1.0)
    assert values["charge_discharge_throughput_balance"] == pytest.approx(1.0)
    assert values["balanced_window_energy_return_ratio"] == pytest.approx(0.75)
    assert record["applicability"]["status"] == "applicable"


def test_relaxation_summary_normalizes_recovery_direction() -> None:
    records = []
    deltas = [
        (-0.03, "charge"),
        (-0.02, "charge"),
        (-0.01, "charge"),
        (0.02, "discharge"),
        (0.03, "discharge"),
        (0.04, "discharge"),
    ]
    for index, (delta, previous_phase) in enumerate(deltas):
        records.append(
            make_record(
                record_id=f"rest:{index}",
                record_type="response.rest_and_thermal",
                cell_id="cell",
                cycle_scope=None,
                source_intervals=[
                    {
                        "start_row": index * 10,
                        "end_row": index * 10 + 9,
                        "start_time_s": index * 100.0,
                        "end_time_s": index * 100.0 + 60.0,
                    }
                ],
                attributes={"previous_phase": previous_phase},
                metrics={
                    "voltage_change_at_30s": metric(delta, "V"),
                    "voltage_change_at_60s": metric(2 * delta, "V"),
                },
                provider="PyProBE+BFL",
                method_name="test",
                provider_version="test",
            )
        )

    record = analyze_relaxation_summary(
        records, config=AnalysisConfig(), cell_id="cell", cycle_id=None
    )

    metrics = record["metrics"]
    assert metrics["eligible_rest_count_30s"]["value"] == 6
    assert metrics["polarization_recovery_q50_30s"]["value"] == pytest.approx(0.025)
    assert metrics["positive_recovery_fraction_30s"]["value"] == 1.0
    assert len(record["source_intervals"]) == 6
    assert record["applicability"]["status"] == "applicable"


def test_relaxation_signature_requires_phase_conditioned_rests() -> None:
    records = [
        make_record(
            record_id=f"rest:{index}",
            record_type="response.rest_and_thermal",
            cell_id="cell",
            cycle_scope=None,
            source_intervals=[
                {
                    "start_row": index,
                    "end_row": index,
                    "start_time_s": float(index),
                    "end_time_s": float(index + 60),
                }
            ],
            attributes={"previous_phase": None},
            metrics={"voltage_change_at_30s": metric(0.01, "V")},
            provider="PyProBE+BFL",
            method_name="test",
            provider_version="test",
        )
        for index in range(3)
    ]

    record = analyze_relaxation_summary(
        records, config=AnalysisConfig(), cell_id="cell", cycle_id=None
    )

    assert record["metrics"]["eligible_rest_count_30s"]["value"] == 0
    assert record["metrics"]["unconditioned_rest_segment_count"]["value"] == 3
    assert record["applicability"]["status"] == "not_computable"


def test_relaxation_signature_keeps_two_conditioned_members_as_partial() -> None:
    records = []
    for index, (delta, previous_phase) in enumerate([(-0.02, "charge"), (0.7, "discharge")]):
        records.append(
            make_record(
                record_id=f"rest:{index}",
                record_type="response.rest_and_thermal",
                cell_id="cell",
                cycle_scope=None,
                source_intervals=[
                    {
                        "start_row": index,
                        "end_row": index + 1,
                        "start_time_s": float(index * 100),
                        "end_time_s": float(index * 100 + 60),
                    }
                ],
                attributes={"previous_phase": previous_phase, "preceding_mode": "test"},
                metrics={
                    "duration": metric(60.0, "s"),
                    "voltage_change_at_60s": metric(delta, "V"),
                },
                provider="PyProBE+BFL",
                method_name="test",
                provider_version="test",
            )
        )

    record = analyze_relaxation_summary(
        records, config=AnalysisConfig(), cell_id="cell", cycle_id=None
    )

    assert record["applicability"]["status"] == "partial"
    assert record["metrics"]["eligible_rest_count_60s"]["value"] == 2
    assert record["metrics"]["absolute_voltage_change_q50_60s"]["status"] == "not_computable"
    assert [item["record_id"] for item in record["attributes"]["member_summaries"]] == [
        "rest:0",
        "rest:1",
    ]

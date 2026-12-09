import json

import polars as pl
import pytest

from battery_feature_lab import analyze_cycle_summary
from battery_feature_lab.analysis.cycle_capacity import reported_cycle_records


def _summary():
    return pl.DataFrame({
        "cycle_index": [1],
        "charge_capacity_ah": [0.0],
        "discharge_capacity_ah": [9.1667],
        "source_file": ["run.xlsx"],
        "source_row": [2],
        "source_sheet": ["cycle"],
        "source_kind": ["neware"],
        "source_start": ["2025-08-18 10:11:54"],
        "source_end": ["2025-08-18 10:11:57"],
    })


def test_reconciliation_keeps_reported_and_integrated_totals_with_tied_clock():
    frame = pl.DataFrame({
        "cycle_index": [1, 1, 1, 1],
        "test_time_s": [0.0, 0.0, 1.0, 3.0],
        "_source_row": [0, 1, 2, 3],
        "current_a": [0.0, -200.0, -200.0, -200.0],
        "date_time": ["2025-08-18 10:11:54", "2025-08-18 10:11:54",
                      "2025-08-18 10:11:55", "2025-08-18 10:11:57"],
    })
    interval = {"start_row": 0, "end_row": 3, "start_time_s": 0, "end_time_s": 3}
    results = reported_cycle_records(
        _summary(), "cell", frame=frame, cycle_id_source="source",
        cycle_summaries=[{"cycle_id": 1, "source_interval": interval}],
    )
    row = results[0]
    assert row["source_intervals"] == [interval]
    assert row["attributes"]["reported_source"]["row"] == 2
    assert row["metrics"]["discharge_capacity_reported"]["value"] == 9.1667
    assert row["metrics"]["discharge_capacity_integrated"]["value"] == pytest.approx(1 / 6)
    assert row["quality"]["flags"] == ["discharge_capacity_disagreement"]

    short = reported_cycle_records(
        _summary(), "cell", frame=frame.head(3), cycle_id_source="source",
        cycle_summaries=[{"cycle_id": 1}],
    )[0]
    assert short["attributes"]["comparison_status"] == "cycle_clock_bounds_do_not_match"
    assert short["metrics"]["discharge_capacity_difference"]["value"] is None
    repeated = pl.concat([_summary(), _summary().with_columns(pl.lit(3, pl.Int64).alias("source_row"))])
    assert all(r["attributes"]["comparison_status"] == "duplicate_reported_cycle_id"
               for r in reported_cycle_records(repeated, "cell", frame=frame, cycle_id_source="source",
                                               cycle_summaries=[{"cycle_id": 1}]))


def test_summary_only_keeps_reported_value(tmp_path):
    summary = tmp_path / "cycles.parquet"
    _summary().write_parquet(summary)
    output = analyze_cycle_summary(summary, tmp_path / "results.json")
    row = json.loads(output.read_text())["records"][0]
    assert row["metrics"]["discharge_capacity_reported"]["value"] == 9.1667
    assert row["metrics"]["discharge_capacity_integrated"]["reason"] == "no_sample_recording"
    assert row["source_intervals"] == []

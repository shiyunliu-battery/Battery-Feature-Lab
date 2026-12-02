"""BDS 0.7.1 and later write new BDF labels for the cycler step, the source record and sensor T1;
BFL maps them, and the earlier labels, back to its canonical columns."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from battery_feature_lab.analysis.adapters import _bdf_renames, convert_with_bds


def test_the_labels_bds_writes_reach_the_canonical_columns(tmp_path: Path) -> None:
    source = tmp_path / "cell.csv"
    rows = ["Test Time (s),Step ID,Record ID,Current (A),Voltage (V),T1"]
    for k in range(20):
        rows.append(f"{k * 10},{1 if k < 10 else 2},{k + 1},{0.0 if k < 10 else -1.0},{3.6 - 0.01 * k:.3f},{25 + 0.1 * k:.1f}")
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")

    frame, _ = convert_with_bds(source, tmp_path / "normalized.parquet", tmp_path / "report.json")

    assert {"step_index", "record_index", "temperature_t1_deg_c"} <= set(frame.columns)
    assert frame["step_index"].to_list() == [1] * 10 + [2] * 10
    assert frame["temperature_t1_deg_c"].to_list()[0] == 25.0


def test_a_current_label_wins_over_a_legacy_one() -> None:
    columns = ["Test Time / s", "Step ID", "Step Count / 1", "Surface Temperature T1 / degC"]
    renames = _bdf_renames(columns)
    assert renames["Step ID"] == "step_index"
    assert "Step Count / 1" not in renames
    assert renames["Surface Temperature T1 / degC"] == "temperature_t1_deg_c"
    frame = pl.DataFrame({c: [1.0] for c in columns}).rename(renames)
    assert frame.columns.count("step_index") == 1

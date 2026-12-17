"""Reported cycle totals and independent integration of matched recordings."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import bds
import numpy as np
import polars as pl

from battery_feature_lab.analysis.schema import make_record, metric
from battery_feature_lab.timing import step_support

RECORD_TYPE = "response.reported_cycle_capacity"
_DIRECTIONS = ("charge", "discharge")
_REQUIRED = {
    "cycle_index", "charge_capacity_ah", "discharge_capacity_ah", "source_file", "source_sheet",
    "source_row", "source_kind", "source_start", "source_end",
}


def load_reported_cycles(source: Path, summary_path: Path | None = None) -> pl.DataFrame | None:
    """Use the BDS summary reader for raw workbooks, or read its exported table."""
    if summary_path is not None:
        table = pl.read_parquet(summary_path)
        if missing := _REQUIRED - set(table.columns):
            raise ValueError(f"{summary_path}: invalid BDS cycle summary, missing {sorted(missing)}")
        if table.is_empty() or table.select("source_file", "source_sheet", "source_kind").unique().height != 1:
            raise ValueError(f"{summary_path}: cycle summary needs one source worksheet and at least one row")
        return table
    reader = getattr(bds, "read_cycle_summary", None)
    return reader(source) if reader is not None and source.suffix.lower() in {".xls", ".xlsx"} else None


def reported_cycle_records(
    summary: pl.DataFrame,
    cell_id: str,
    *,
    frame: pl.DataFrame | None = None,
    cycle_summaries: list[dict[str, Any]] | None = None,
    cycle_id_source: str = "absent",
) -> list[dict[str, Any]]:
    """Keep each original worksheet row and compare only demonstrably matched scopes."""
    entries = list(summary.iter_rows(named=True))
    indexes = Counter(row["cycle_index"] for row in entries)
    observed = {item["cycle_id"]: item for item in cycle_summaries or ()}
    clocks = next(
        (name for name in ("date_time", "Date Time ISO", "Source Wall Time") if frame is not None and name in frame),
        None,
    )
    groups = (
        frame.filter(pl.col("cycle_index").is_in(list(indexes))).partition_by("cycle_index", as_dict=True)
        if frame is not None and clocks is not None and "cycle_index" in frame and cycle_id_source in {"source", "joined"}
        else {}
    )
    records = []
    for row in entries:
        cycle = row["cycle_index"]
        interval = []
        quality = []
        integrals = {}
        samples = groups.get((cycle,))
        if indexes[cycle] > 1:
            reason = "duplicate_reported_cycle_id"
            quality.append(reason)
        elif frame is None:
            reason = "no_sample_recording"
        elif samples is None or cycle not in observed or clocks is None:
            reason = "cycle_scope_unverified"
        else:
            coordinates = observed[cycle].get("source_interval")
            integrals, reason = _integrate_matched_cycle(row, samples, clocks)
            if integrals and coordinates is not None:
                interval = [coordinates]

        metrics = {}
        for direction in _DIRECTIONS:
            reported = row[f"{direction}_capacity_ah"]
            recomputed, spread = integrals.get(direction, (None, None))
            difference = recomputed - reported if recomputed is not None and reported is not None else None
            # This is a reconciliation threshold, not a test specification.
            tolerance = max(0.001, spread) if difference is not None else None
            if difference is not None and abs(difference) > tolerance:
                quality.append(f"{direction}_capacity_disagreement")
            metrics[f"{direction}_capacity_reported"] = metric(reported, "Ah", reason="source_cell_empty" if reported is None else None)
            metrics[f"{direction}_capacity_integrated"] = metric(recomputed, "Ah", reason=reason)
            metrics[f"{direction}_capacity_difference"] = metric(difference, "Ah", reason=(reason or "source_cell_empty") if difference is None else None)
            metrics[f"{direction}_comparison_tolerance"] = metric(tolerance, "Ah", reason=(reason or "source_cell_empty") if tolerance is None else None)
        locator = {
            "file": row["source_file"], "sheet": row["source_sheet"], "row": row["source_row"],
            "start": row["source_start"], "end": row["source_end"],
            "charge_column": row.get("charge_capacity_column"),
            "discharge_column": row.get("discharge_capacity_column"),
            "charge_unit": row.get("charge_capacity_source_unit"),
            "discharge_unit": row.get("discharge_capacity_source_unit"),
        }
        records.append(make_record(
            record_id=f"{RECORD_TYPE}:{row['source_row']}",
            record_type=RECORD_TYPE,
            cell_id=cell_id,
            cycle_scope=cycle,
            source_intervals=interval,
            attributes={"reported_source": locator, "reported_source_kind": row["source_kind"],
                        "comparison_status": reason or "matched_clock_bounds"},
            metrics=metrics,
            provider="BDS+BFL",
            provider_version=bds.__version__,
            method_name="worksheet_cycle_total_and_previous_sample_integration_v1",
            parameters={"absolute_tolerance_floor_ah": 0.001, "tolerance_includes_quadrature_spread": True},
            quality_status="warning" if quality else "ok",
            quality_flags=quality,
            interpretation_limits=[
                "A reported cycle total describes the source programme window.",
                "Only matched clock bounds and an identified cycle support a difference.",
            ],
        ))
    return records


def _clock(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _matching_clock(reported: Any, observed: Any) -> bool:
    source, sample = _clock(reported), _clock(observed)
    if source is None or sample is None:
        return False
    # A recorder can use the workbook's local clock without an offset.
    if (source.tzinfo is None) != (sample.tzinfo is None):
        return False
    return source == sample


def _integrate_matched_cycle(
    row: dict[str, Any], frame: pl.DataFrame, clock: str
) -> tuple[dict[str, tuple[float, float]], str | None]:
    starts, ends = frame[clock].first(), frame[clock].last()
    if not _matching_clock(row["source_start"], starts) or not _matching_clock(row["source_end"], ends):
        return {}, "cycle_clock_bounds_do_not_match"
    if frame.height < 2:
        return {}, "insufficient_sample_coverage"
    # Sort back into acquisition order for clock validation and deterministic treatment of ties.
    ordered = frame.sort("_source_row") if "_source_row" in frame.columns else frame
    dt = np.diff(ordered["test_time_s"].cast(pl.Float64).to_numpy())
    current = ordered["current_a"].cast(pl.Float64).to_numpy()
    if np.any(dt < 0) or not np.all(np.isfinite(dt)) or not np.all(np.isfinite(current)) or not np.any(dt > 0):
        return {}, "invalid_sample_clock_or_current"
    edges, _ = step_support(ordered)
    edges[0] = ordered["test_time_s"][0]  # matched sample window only
    integrals = {}
    for direction in _DIRECTIONS:
        rate = np.maximum(current if direction == "charge" else -current, 0.0)
        left = float(np.dot(rate, np.diff(edges)) / 3600.0)
        trapezoid = float(np.dot((rate[:-1] + rate[1:]) / 2.0, dt) / 3600.0)
        integrals[direction] = (left, abs(left - trapezoid))
    return integrals, None

"""GITT on real data: a DLR anode half-cell titration and CALB 58 Ah full-cell rest points."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from battery_feature_lab.analysis import test_structure as ts
from battery_feature_lab.analysis.schema import AnalysisConfig
from battery_feature_lab.analysis.test_records import analyze_test_structure

EXCERPT = Path(__file__).parent / "data" / "gitt" / "dlr_anode_gitt_excerpt.csv.gz"
CONFIG = AnalysisConfig()
# The authors' own OCV table for this titration (Zenodo 10.5281/zenodo.18772167,
# N21700-BAK-CG50-DLR-anode-01-qOCV-GITT-lithiation.bdf.csv), its first seven rows.
PUBLISHED_V = [0.999512486, 0.58109417, 0.446071304, 0.371503591, 0.334887221, 0.315625484, 0.300559374]
PUBLISHED_AH = [0.0, 0.000169337, 0.000338672, 0.000508008, 0.000677345, 0.000846683, 0.001016018]


def dlr_frame() -> pl.DataFrame:
    with gzip.open(EXCERPT) as stream:
        raw = pl.read_csv(stream.read())
    return raw.select(
        (pl.col("Time_h") * 3600).alias("test_time_s"),
        pl.col("I_A").alias("current_a"),
        pl.col("U_V").alias("voltage_v"),
        pl.col("Line").alias("step_index"),
    ).with_row_index("_source_row").with_columns(pl.col("_source_row").alias("record_index"))


def dlr_titration():
    signal = ts.build_signal(dlr_frame(), CONFIG)
    runs = ts.merge_runs(signal)
    limits = ts.voltage_limits(runs, None, CONFIG.policy("voltage_limit_tolerance_v"))
    basis = ts.soc_basis(signal, runs, limits, None)
    return signal, basis, ts.find_gitt(signal, basis["reference_capacity_ah"], CONFIG)


def test_a_titration_alone_sets_its_own_capacity_scale():
    _, basis, _ = dlr_titration()
    assert basis["status"] == "not_available"
    assert basis["reference_basis"].startswith("largest swing of the net charge")
    assert basis["reference_capacity_ah"] > 5 * PUBLISHED_AH[1]  # not one titration step


def test_rests_split_into_programme_steps_are_one_rest():
    _, _, groups = dlr_titration()
    (group,) = groups
    assert len(group) == 6
    assert min(step["rest_after_s"] for step in group) > 3600
    first, last = group[0]["rest_after"]
    assert last > first  # several programme lines joined


def test_points_reproduce_the_published_ocv_without_a_soc_basis():
    signal, basis, (group,) = dlr_titration()
    points = ts.gitt_points(signal, basis["soc"], group, CONFIG)
    assert [p["after_step"] for p in points] == list(range(7))
    assert [p["voltage_v"] for p in points] == PUBLISHED_V  # last rest sample, the step's own record excluded
    assert np.allclose([p["charge_ah"] for p in points], PUBLISHED_AH, rtol=0.01, atol=1e-7)
    assert all(p["soc"] is None for p in points)
    assert all(p["end_drift_v_per_h"] is not None for p in points)


def test_each_titration_is_its_own_record():
    records = analyze_test_structure(dlr_frame(), CONFIG, cell_id="dlr-anode-01")
    (table,) = [r for r in records if r["record_type"] == "response.gitt_ocv"]
    assert table["attributes"]["direction"] == "discharge"
    assert table["attributes"]["gitt_record_id"] == "operation.gitt:0"
    assert table["series"]["voltage_v"] == PUBLISHED_V
    assert ts.WEPPNER_HUGGINS in table["method"]["references"]


# CALB 58 Ah cell 4 (Zenodo 10.5281/zenodo.22301764, CC BY 4.0): BFL rest points of its discharge and its
# charge titration between 28 % and 63 % SOC. The branches differ by up to 17 mV.
DISCHARGE = [(0.6322, 3.8601), (0.5883, 3.8068), (0.5444, 3.7532), (0.5005, 3.7185), (0.4565, 3.6891),
             (0.4126, 3.669), (0.3687, 3.653), (0.3248, 3.6387), (0.2808, 3.624)]
CHARGE = [(0.2808, 3.6394), (0.3247, 3.6524), (0.3687, 3.6663), (0.4126, 3.6829), (0.4565, 3.7039),
          (0.5005, 3.7278), (0.5444, 3.768), (0.5883, 3.824), (0.6322, 3.8766)]


def test_charge_and_discharge_titrations_stay_apart_as_their_measured_points():
    tables = [
        (direction, [{"soc": s, "voltage_v": v} for s, v in points])
        for direction, points in (("discharge", DISCHARGE), ("charge", CHARGE))
    ]
    sources = ts.ocv_sources({"segments": [], "v": np.array([])}, np.array([]), [], tables, [], CONFIG)
    branches = sources["gitt"]["branches"]
    assert set(branches) == {"charge", "discharge"}
    # every point is a titration's measured rest end, nothing interpolated or averaged
    assert [(p["soc"], p["voltage_v"]) for p in branches["discharge"]] == sorted(DISCHARGE)
    assert [(p["soc"], p["voltage_v"]) for p in branches["charge"]] == sorted(CHARGE)
    # a charge pulse never takes the discharge branch's slope
    only_discharge = {"kind": "points", "branches": {"discharge": branches["discharge"]}}
    assert ts.ocv_slope_v_per_soc(only_discharge, 0.45, direction="charge") is None
    assert ts.ocv_slope_v_per_soc(only_discharge, 0.45, direction="discharge") is not None
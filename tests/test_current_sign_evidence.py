"""Current direction into BFL on real data. The DLR anode GITT excerpt has the authors' renamed headers, so BDS
knows no sign convention for it: it is accepted on its voltage response, and refused with its current negated."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest

import battery_feature_lab as bfl

EXCERPT = Path(__file__).parent / "data" / "gitt" / "dlr_anode_gitt_excerpt.csv.gz"


def _source(tmp_path: Path, *, negate: bool) -> Path:
    with gzip.open(EXCERPT) as stream:
        frame = pl.read_csv(stream.read())
    if negate:
        frame = frame.with_columns(-pl.col("I_A"))
    path = tmp_path / "dlr-anode-gitt.csv"
    frame.write_csv(path)
    return path


def test_a_file_without_a_sign_convention_is_accepted_on_its_voltage_response(tmp_path: Path) -> None:
    bfl.analyze(_source(tmp_path, negate=False), tmp_path / "out")

    metadata = json.loads((tmp_path / "out" / "bds_conversion_report.json").read_text(encoding="utf-8"))["metadata"]
    assert metadata["current_sign_normalization"]["effective_sign"] is None  # no convention from the source
    check = metadata["current_sign_sanity"]
    assert (check["status"], check["confidence"]) == ("ok", "high")
    assert check["agreement_pairs"] / check["checked_pairs"] > 0.99


def test_a_negated_current_is_refused_and_leaves_no_analysis_input(tmp_path: Path) -> None:
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="current-sign-contradicted"):
        bfl.analyze(_source(tmp_path, negate=True), output)

    assert list(output.iterdir()) == []

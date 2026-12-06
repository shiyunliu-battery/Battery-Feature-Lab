"""The rest-current threshold reaches the analysis from ``analyze`` and the CLI.

Without a source step type, phase segments are cut where the current crosses the threshold. These
tests use an Arbin-style export without step or step-type columns whose rest current reads a few
milliamps, as a large cell on a high-range channel does.
"""

from __future__ import annotations

import json
from pathlib import Path

import bfl
from battery_feature_lab.cli import main


def _noisy_rest_csv(tmp_path: Path) -> Path:
    """Charge 20 A for 300 s, rest 600 s with +/-3 mA noise, discharge 20 A for 300 s; 1 s samples."""

    rows = ["Data_Point,Test_Time(s),Current(A),Voltage(V)"]
    t = 0
    for current, seconds, v0, slope in ((20.0, 300, 3.3, 0.001), (None, 600, 3.6, 0.0), (-20.0, 300, 3.55, -0.001)):
        for k in range(seconds):
            value = current if current is not None else (0.003 if k % 2 else -0.002)
            rows.append(f"{t + 1},{t},{value},{v0 + slope * k:.5f}")
            t += 1
    path = tmp_path / "cell.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _phases(out: Path) -> list[str]:
    records = json.loads((out / "analysis_evidence.json").read_text(encoding="utf-8"))["records"]
    return [r["attributes"]["phase"] for r in records if r["record_type"] == "operation.phase_segment"]


def test_the_default_threshold_cuts_the_rest_noise_into_segments(tmp_path) -> None:
    bfl.analyze(_noisy_rest_csv(tmp_path), output_dir=tmp_path / "out", input_adapter="bds")
    assert len(_phases(tmp_path / "out")) > 100


def test_a_threshold_above_the_noise_gives_charge_rest_discharge(tmp_path) -> None:
    bfl.analyze(_noisy_rest_csv(tmp_path), output_dir=tmp_path / "out", input_adapter="bds",
                rest_current_threshold_a=0.04)
    assert _phases(tmp_path / "out") == ["charge", "rest", "discharge"]
    records = json.loads((tmp_path / "out" / "analysis_evidence.json").read_text(encoding="utf-8"))["records"]
    segment = next(r for r in records if r["record_type"] == "operation.phase_segment")
    assert json.dumps(segment).count('"rest_current_threshold_a": 0.04') >= 1


def test_the_cli_passes_the_threshold(tmp_path) -> None:
    assert main(["analyze", str(_noisy_rest_csv(tmp_path)), "--output-dir", str(tmp_path / "out"),
                 "--input-adapter", "bds", "--rest-current-threshold-a", "0.04"]) == 0
    assert _phases(tmp_path / "out") == ["charge", "rest", "discharge"]

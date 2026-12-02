"""Impedance spectra computed from time-domain records of a periodic excitation.

The records are written here: an odd random-phase multisine current through a circuit of known impedance
(a series resistance and one RC element), with the voltage the circuit gives, so the computed spectrum can be
checked against the impedance it must return.
"""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import polars as pl
import pytest

import bfl
from battery_feature_lab.eis.analysis import interpolate_impedance
from battery_feature_lab.eis.timedomain import (
    NoSpectrumComputed,
    TimeDomainConfig,
    excited_from_reference,
    spectra_from_records,
)

F0, FS = 1.0, 256.0                     # 1 Hz fundamental, 256 samples per period
EXCITED = (1, 3, 7, 9, 13, 15, 21, 27)  # odd lines, some odd ones left out to detect distortion
R0, R1, C1 = 0.020, 0.010, 0.5


def true_z(f: np.ndarray) -> np.ndarray:
    return R0 + R1 / (1 + 2j * np.pi * f * R1 * C1)


def record(periods: int = 4, *, noise: float = 0.0, drift: float = 0.0, ocv: float = 3.7, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(periods * FS / F0)
    t = np.arange(n) / FS
    phases = rng.uniform(0, 2 * np.pi, len(EXCITED))
    i = np.zeros(n)
    v = np.full(n, ocv) + drift * t
    for k, phase in zip(EXCITED, phases, strict=True):
        z = true_z(np.array([k * F0]))[0]
        i += 0.1 * np.cos(2 * np.pi * k * F0 * t + phase)
        v += 0.1 * abs(z) * np.cos(2 * np.pi * k * F0 * t + phase + np.angle(z))
    v += noise * rng.standard_normal(n)
    return pl.DataFrame({"test_time_s": t, "current_a": i, "voltage_v": v})


def test_the_impedance_of_a_known_circuit_is_recovered_at_the_excited_lines():
    table, report = spectra_from_records(record(), TimeDomainConfig(fundamental_hz=F0))
    assert table["harmonic"].to_list() == list(EXCITED)                       # detected from the current
    z = table["Zre_exp_Ohm"].to_numpy() + 1j * table["Zim_exp_Ohm"].to_numpy()
    assert np.allclose(z, true_z(table["Frequency_Hz"].to_numpy()), rtol=1e-9, atol=1e-12)
    (entry,) = report["records"]
    assert entry["periods_used"] == 4 and entry["period_samples"] == 256 and entry["status"] == "computed"
    assert entry["excitation_rms_a"] == pytest.approx(0.1 * np.sqrt(len(EXCITED) / 2), rel=1e-6)


def test_noise_gives_a_standard_deviation_and_a_signal_to_noise_ratio():
    table, report = spectra_from_records(record(periods=8, noise=1e-4), TimeDomainConfig(fundamental_hz=F0))
    sigma = table["sigma_Z_Ohm"].to_numpy()
    z = table["Zre_exp_Ohm"].to_numpy() + 1j * table["Zim_exp_Ohm"].to_numpy()
    error = np.abs(z - true_z(table["Frequency_Hz"].to_numpy()))
    assert np.all(sigma > 0) and np.median(error / sigma) < 3                  # sigma is of the size of the error
    entry = report["records"][0]
    assert entry["snr_voltage_median"] > 10
    assert entry["odd_nonexcited_to_excited"] < 0.1 and entry["even_nonexcited_to_excited"] < 0.1


def test_a_linear_drift_moves_the_low_lines_unless_it_is_removed():
    drifting = record(drift=1e-3)
    raw, _ = spectra_from_records(drifting, TimeDomainConfig(fundamental_hz=F0))
    removed, report = spectra_from_records(drifting, TimeDomainConfig(fundamental_hz=F0, detrend="linear"))
    truth = true_z(np.array([F0]))[0]
    low = lambda t: complex(t["Zre_exp_Ohm"][0], t["Zim_exp_Ohm"][0])
    assert abs(low(removed) - truth) < abs(low(raw) - truth) / 10
    assert report["records"][0]["removed_voltage_slope_v_per_s"] == pytest.approx(1e-3, rel=0.05)   # the multisine biases a straight-line fit slightly


def test_records_are_named_by_their_group_and_a_short_one_is_refused():
    long, short = record(periods=4).with_columns(pl.lit(1).alias("burst")), record(periods=1, seed=2).head(200).with_columns(pl.lit(2).alias("burst"))
    short = short.with_columns(pl.col("test_time_s") + 10.0)
    table, report = spectra_from_records(pl.concat([long, short]), TimeDomainConfig(fundamental_hz=F0, group_columns=("burst",)))
    assert set(table["Spectrum_ID"]) == {"1"}
    refused = report["records"][1]
    assert refused["status"] == "not_computable" and "whole period" in refused["reason"]


def test_a_period_that_is_not_a_whole_number_of_samples_is_refused():
    with pytest.raises(ValueError, match="not a whole number"):
        spectra_from_records(record(), TimeDomainConfig(fundamental_hz=F0 * 1.001))


def test_declared_lines_and_the_reference_waveform():
    t = np.arange(256) / FS
    reference = sum(np.cos(2 * np.pi * k * t) for k in EXCITED)
    assert excited_from_reference(reference) == list(EXCITED)
    table, report = spectra_from_records(record(), TimeDomainConfig(fundamental_hz=F0, excited_harmonics=(1, 3)))
    assert table["harmonic"].to_list() == [1, 3] and report["records"][0]["excited_harmonics_basis"] == "declared"


@pytest.mark.skipif(importlib.util.find_spec("impedance") is None, reason="Lin-KK needs battery-feature-lab[eis]")
def test_the_entry_point_writes_the_spectra_their_report_and_the_eis_analysis(tmp_path):
    source = tmp_path / "records.csv"
    pl.concat([record(seed=s).with_columns(pl.lit(s).alias("burst"),
                                           pl.col("test_time_s") + 10.0 * s) for s in (1, 2)]).write_csv(source)
    result = bfl.analyze_eis_time_domain(source, tmp_path / "out", fundamental_hz=F0, group_columns=("burst",), run_fit=False,
                                         minimum_provider_points=6)   # eight lines: below the default of 12
    names = {p.name for p in result.files}
    assert {"time_domain_spectra.csv", "time_domain_report.json", "analysis_results.json", "eis_conversion_report.json"} <= names
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["computed"] == 2 and report["input"]["file"] == "records.csv"
    validation = json.loads(result.eis.analysis_validation_path.read_text(encoding="utf-8"))
    assert validation["source"] == {"filename": "time_domain_spectra.csv", "sha256": report["spectra"]["sha256"]}
    results = json.loads(result.eis.analysis_results_path.read_text(encoding="utf-8"))
    kk = [r for r in results["dimensions"]["response"] if r["record_type"] == "response.eis_kk"]
    assert len(kk) == 2 and all(r["metrics"]["maximum_normalized_residual"]["value"] < 0.01 for r in kk)


def test_a_probe_at_a_measured_frequency_takes_that_point_also_in_a_spectrum_of_one_point():
    z = np.array([0.03 - 0.001j, 0.02 - 0.002j, 0.01 - 0.003j])
    assert interpolate_impedance(np.array([10.0]), z[:1], 10.0) == z[0]
    assert interpolate_impedance(np.array([10.0]), z[:1], 1.0) is None          # one point brackets no other frequency
    assert interpolate_impedance(np.array([1.0, 10.0, 100.0]), z, 10.0) == z[1]
    assert interpolate_impedance(np.array([3 * 0.1]), z[:1], 0.3) == z[0]     # k * f0 in floating point
    assert interpolate_impedance(np.array([10.0, 10.0]), z[:2], 10.0) is None  # a duplicated frequency stays ambiguous


@pytest.mark.skipif(importlib.util.find_spec("impedance") is None, reason="Lin-KK needs battery-feature-lab[eis]")
def test_a_single_sine_gives_its_probe_and_a_gap_at_any_other_frequency(tmp_path):
    t = np.arange(int(4 * FS)) / FS
    z = true_z(np.array([F0]))[0]
    source = tmp_path / "sine.csv"
    pl.DataFrame({"test_time_s": t, "current_a": 0.1 * np.cos(2 * np.pi * F0 * t),
                  "voltage_v": 3.7 + 0.1 * abs(z) * np.cos(2 * np.pi * F0 * t + np.angle(z))}).write_csv(source)
    result = bfl.analyze_eis_time_domain(source, tmp_path / "out", fundamental_hz=F0, run_fit=False,
                                         probe_frequencies_hz=(F0, 10 * F0))
    results = json.loads(result.eis.analysis_results_path.read_text(encoding="utf-8"))
    (spectrum,) = [r for r in results["dimensions"]["response"] if r["record_type"] == "response.eis_spectrum"]
    metrics = spectrum["metrics"]
    assert metrics["z_real_at_1_hz"]["value"] == pytest.approx(z.real, rel=1e-9)
    assert metrics["z_imag_at_1_hz"]["value"] == pytest.approx(z.imag, rel=1e-9)
    assert metrics["z_real_at_10_hz"]["value"] is None
    assert metrics["z_real_at_10_hz"]["reason"] == "frequency_not_bracketed_or_duplicate_grid"


def test_an_input_with_no_computable_record_writes_its_report_and_raises(tmp_path):
    source = tmp_path / "short.csv"
    record(periods=1).head(200).write_csv(source)
    with pytest.raises(NoSpectrumComputed, match="no spectrum could be computed") as raised:
        bfl.analyze_eis_time_domain(source, tmp_path / "out", fundamental_hz=F0, run_fit=False)
    assert isinstance(raised.value, ValueError)
    assert raised.value.report_path == tmp_path / "out" / "time_domain_report.json"
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["time_domain_report.json"]
    report = json.loads(raised.value.report_path.read_text(encoding="utf-8"))
    assert report == raised.value.report
    assert report["computed"] == 0 and report["not_computable"] == 1 and report["spectra"] is None
    assert report["input"]["file"] == "short.csv" and len(report["input"]["sha256"]) == 64
    (entry,) = report["records"]
    assert entry["status"] == "not_computable" and "whole period" in entry["reason"]

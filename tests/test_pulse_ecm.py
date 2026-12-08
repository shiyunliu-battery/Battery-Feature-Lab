"""The step-timed DC measurement and passive RC identification."""

import numpy as np
import polars as pl
import pytest

from battery_feature_lab.analysis import ecm_fit, test_structure
from battery_feature_lab.analysis.pulse_ecm import pulse_checkpoint
from battery_feature_lab.analysis.schema import AnalysisConfig

R0 = 0.014
CURRENT_A = -3.0
CAPACITY_AH = 2.6
OCV_SLOPE = 0.9
DURATION_S = 10.0


def _test_signal(branches, *, first_sample_s=0.02, native_basytec=False):
    pre_rest = np.arange(-80.0, 0.0, 1.0)
    pulse_times = np.arange(first_sample_s, DURATION_S, 0.05)
    recovery = np.arange(0.02, 40.0, 0.2)
    times = np.r_[pre_rest, pulse_times, DURATION_S + recovery]
    step_time = np.r_[pre_rest + 80.0, pulse_times, recovery]
    pulse_current = np.r_[np.zeros(pre_rest.size), np.full(pulse_times.size, CURRENT_A),
                          np.zeros(recovery.size)]
    ocv = 3.8 + OCV_SLOPE * CURRENT_A * np.clip(times, 0.0, DURATION_S) / (3600 * CAPACITY_AH)
    voltage = ocv + R0 * pulse_current
    for resistance, tau in branches:
        voltage += (
            CURRENT_A * resistance * -np.expm1(-np.clip(times, 0.0, DURATION_S) / tau)
            * np.exp(-np.maximum(times - DURATION_S, 0.0) / tau)
        )
    frame = pl.DataFrame({
        "test_time_s": times + 100.0,
        "step_time_s": step_time,
        "current_a": pulse_current,
        "voltage_v": voltage,
        "_source_row": np.arange(times.size),
        "record_index": np.arange(1, times.size + 1),
        "step_index": np.repeat([1, 2, 3], [pre_rest.size, pulse_times.size, recovery.size]),
    })
    if native_basytec:
        frame = frame.with_columns(
            pl.col("step_time_s").alias("raw:t-Step[s]"),
            pl.col("test_time_s").alias("step_time_s"),
            pl.when(pl.col("step_index") == 2).then(pl.lit("Discharge"))
            .otherwise(pl.lit("Pause")).alias("raw:Command"),
            pl.when(pl.col("_source_row") == pre_rest.size).then(0.0009)
            .otherwise(pl.col("current_a")).alias("current_a"),
        )
    signal = test_structure.build_signal(frame, AnalysisConfig())
    pulse = {**signal["segments"][1], "segment": 1, "direction": "discharge"}
    return signal, pulse


def _fit_records(signal, pulse, *, method="auto"):
    return ecm_fit.analyze_ecm(
        signal, {"blocks": [[pulse]]},
        {
            "reference_capacity_ah": CAPACITY_AH,
            "status": "anchored_by_measured_full_charge_and_discharge",
            "scale": "declared_voltage_window",
            "soc": np.full(signal["t"].size, 0.5),
        },
        {"pulse_rest": {"points": []}}, "pulse_rest",
        config=AnalysisConfig(ecm_fit=method), cell_id="synthetic-step-clock",
        ocv_slope=lambda source, soc: OCV_SLOPE,
    )


def test_hppc_checkpoint_interpolates_both_signals_with_the_last_eleven_rest_points():
    signal, pulse = _test_signal([(0.007, 0.6)])
    start = pulse["start"]
    signal["v"] = signal["v"].copy()
    signal["i"] = signal["i"].copy()
    signal["v"][start - 11] = 3.789  # one mV change in the eleven-point mean
    signal["i"][start + 1:start + 3] = [-2.98, -3.02]
    first, last = start + 1, start + 2  # 0.07 and 0.12 seconds
    expected_v = 0.4 * signal["v"][first] + 0.6 * signal["v"][last]
    expected_i = 0.4 * signal["i"][first] + 0.6 * signal["i"][last]
    result, reason = pulse_checkpoint(signal, pulse, rest_current_threshold_a=1e-4)
    assert reason is None
    assert result["baseline_samples"] == 11
    assert result["baseline_v"] == pytest.approx(3.799)
    assert result["sample_times_s"] == pytest.approx([0.07, 0.12])
    assert result["voltage_v"] == pytest.approx(expected_v)
    assert result["current_a"] == pytest.approx(expected_i)
    assert result["value_ohm"] == pytest.approx((expected_v - 3.799) / expected_i)


@pytest.mark.parametrize("first_sample,reason", [(0.1002, "dcir_time_not_bracketed"), (0.02, None)])
def test_checkpoint_cannot_extrapolate_from_first_sample(first_sample, reason):
    signal, pulse = _test_signal([(0.007, 0.6)], first_sample_s=first_sample)
    result, reported_reason = pulse_checkpoint(signal, pulse, rest_current_threshold_a=1e-4)
    assert reported_reason == reason
    assert (result is None) == (reason is not None)


def test_missing_step_clock_leaves_dcir_unavailable():
    signal, pulse = _test_signal([(0.007, 0.6)])
    signal["step_clocks"] = {}
    assert pulse_checkpoint(signal, pulse, rest_current_threshold_a=1e-4) == (
        None, "pulse_step_clock_unverified",
    )


def test_retained_basytec_step_clock_can_replace_invalid_standardized_clock():
    signal, pulse = _test_signal([(0.007, 0.6)], native_basytec=True)
    assert len(signal["segments"]) == 3
    assert pulse["phase"] == "discharge"
    assert signal["i"][pulse["start"]] > 0
    result, reason = pulse_checkpoint(signal, pulse, rest_current_threshold_a=1e-4)
    assert reason is None
    assert result["clock"] == "raw:t-Step[s]"
    assert result["sample_times_s"] == pytest.approx([0.07, 0.12])


@pytest.mark.parametrize("branches", [[(0.007, 0.6)], [(0.007, 0.6), (0.008, 5.0)]])
def test_default_pulse_fit_recovers_supported_rc_order_without_pybop(monkeypatch, branches):
    def unexpected_pybop():  # a supported single pulse should never import PyBOP
        raise AssertionError("PyBOP requested by the default single-pulse fit")

    monkeypatch.setattr(ecm_fit, "pybop_available", unexpected_pybop)
    signal, pulse = _test_signal(branches)
    fits = _fit_records(signal, pulse)
    if len(branches) == 1:
        assert not fits[1]["attributes"]["provided"]
    fit = fits[len(branches) - 1]
    assert fit["method"]["provider"] == "SciPy"
    assert fit["attributes"]["provided"], fit["attributes"]["not_provided_reasons"]
    assert fit["attributes"]["dc_resistance_used_as_anchor"]
    assert fit["metrics"]["r_dc_0_1s"]["value"] > fit["metrics"]["r0"]["value"]
    assert fit["metrics"]["r0"]["value"] == pytest.approx(R0, rel=0.02)
    for i, (resistance, tau) in enumerate(branches, start=1):
        assert fit["metrics"][f"r{i}"]["value"] == pytest.approx(resistance, rel=0.04)
        assert fit["metrics"][f"tau{i}"]["value"] == pytest.approx(tau, rel=0.04)
        assert fit["metrics"][f"c{i}"]["value"] == pytest.approx(tau / resistance, rel=0.06)


def test_auto_routes_failed_analytical_fits_to_pybop(monkeypatch):
    calls = []

    def fail_order(window, order, **options):
        calls.append((order, options.get("fit_once")))
        return {"failed": True}

    monkeypatch.setattr(ecm_fit, "fit_order", fail_order)
    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (True, None))
    monkeypatch.setattr(ecm_fit, "pybop_versions", lambda: {"pybop": "test", "pybamm": "test"})
    signal, pulse = _test_signal([(0.007, 0.6)])
    fits = _fit_records(signal, pulse)
    assert calls == [(1, ecm_fit.fit_pulse_once), (2, ecm_fit.fit_pulse_once), (1, None), (2, None)]
    assert all(fit["method"]["provider"] == "PyBOP" for fit in fits)
    assert all(fit["attributes"]["fallback_reason"] == "pulse_optimiser_failed" for fit in fits)


def test_explicit_pybop_unavailable_keeps_measured_dcir(monkeypatch):
    monkeypatch.setattr(ecm_fit, "pybop_available", lambda: (False, "test"))
    signal, pulse = _test_signal([(0.007, 0.6)])
    for fit in _fit_records(signal, pulse, method="pybop"):
        assert fit["method"]["provider"] == "PyBOP"
        assert fit["attributes"]["not_provided_reasons"] == ["pybop_not_importable"]
        assert fit["metrics"]["r0"]["value"] is None
        assert fit["metrics"]["r_dc_0_1s"]["status"] == "ok"

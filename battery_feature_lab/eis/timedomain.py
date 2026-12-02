"""Impedance spectra from time-domain records of a periodic excitation (multisine or single sine).

A record holds current and voltage sampled at a constant rate while a periodic current (or voltage) is applied.
Over a whole number of periods, the discrete Fourier transform of each period gives the current and voltage at
the excited harmonics of the fundamental frequency; the impedance at each excited line is the ratio of the
period-averaged voltage and current spectra:

    Z(k) = mean_p V_p(k) / mean_p I_p(k)

and, from two or more periods, its standard deviation from the scatter of the periods about their means (first
order, with the covariance of current and voltage):

    sigma_Z^2(k) = |Z|^2 (s_V^2/|V|^2 + s_I^2/|I|^2 - 2 Re(s_VI / (V conj(I)))),
    s_X^2 = sum_p |X_p - X|^2 / (P (P - 1))

(Hallemans et al., multisine EIS for Li-ion batteries, Eq. 9 and Appendix B; Pintelon and Schoukens, System
Identification). The lines that are not excited carry noise and nonlinear distortion only: their median voltage,
relative to the excited lines, is reported for the odd and the even lines separately (an odd random-phase
multisine leaves odd lines out to detect odd-order distortion). Nothing is interpolated: a record whose sampling
interval varies, whose period is not a whole number of samples, or which holds less than one whole period after
the periods to skip, gives no spectrum and says why.

Optionally a straight line fitted over the window is removed from current and voltage first (``detrend="linear"``),
as for records taken while the cell is charged, discharged or relaxing; the removed slope is reported, because a
drift also moves the lowest lines.

``spectra_from_records`` returns the spectra as one table (one row per excited line; the column
``Spectrum_ID`` names each record) and a report with each record's settings and diagnostics; ``api.analyze_eis_
time_domain`` writes both and passes the table to ``analyze_eis`` (Lin-KK, circuit fits).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

SCHEMA_VERSION = "bfl.eis-time-domain/0.1"
DETRENDS = ("none", "linear")


@dataclass(frozen=True)
class TimeDomainConfig:
    """How to cut each record into periods and which lines are excited."""

    fundamental_hz: float
    periods: int | None = None                 # whole periods to use, the last ones of each record; None: all
    skip_periods: int = 0                      # whole periods discarded at the start of each record (transient)
    excited_harmonics: tuple[int, ...] | None = None   # indices k of the excited lines (k * fundamental); None: detect
    detection_ratio: float = 1e-2              # detected: |I(k)| above this fraction of the largest |I(k)|
    detrend: str = "none"
    sampling_tolerance: float = 1e-3           # largest |dt - median dt| / median dt accepted as constant sampling
    time_column: str = "test_time_s"
    current_column: str = "current_a"
    voltage_column: str = "voltage_v"
    group_columns: tuple[str, ...] = ()
    sampling_rate_hz: float | None = None      # the instrument's rate, when known; else read from the time column
    current_scale: float = 1.0                 # multiplies the current column to give amperes
    voltage_scale: float = 1.0                 # multiplies the voltage column to give volts
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (isinstance(self.fundamental_hz, (int, float)) and math.isfinite(self.fundamental_hz) and self.fundamental_hz > 0):
            raise ValueError("fundamental_hz must be a positive finite number")
        if self.periods is not None and (not isinstance(self.periods, int) or self.periods < 1):
            raise ValueError("periods must be a positive integer or None")
        if not isinstance(self.skip_periods, int) or self.skip_periods < 0:
            raise ValueError("skip_periods must be a non-negative integer")
        if self.detrend not in DETRENDS:
            raise ValueError(f"detrend must be one of {DETRENDS}")
        if self.excited_harmonics is not None and (
            not self.excited_harmonics or any(not isinstance(k, (int, np.integer)) or k < 1 for k in self.excited_harmonics)
        ):
            raise ValueError("excited_harmonics must be positive integers")
        if not 0 < self.detection_ratio < 1:
            raise ValueError("detection_ratio must be between 0 and 1")
        if not 0 < self.sampling_tolerance < 1:
            raise ValueError("sampling_tolerance must be between 0 and 1")
        if self.sampling_rate_hz is not None and not (math.isfinite(self.sampling_rate_hz) and self.sampling_rate_hz > 0):
            raise ValueError("sampling_rate_hz must be a positive finite number")
        for name in ("current_scale", "voltage_scale"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value != 0):
                raise ValueError(f"{name} must be a non-zero finite number")


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _name(group: dict[str, Any], order: int) -> str:
    if not group:
        return "record"
    return "|".join(f"{key}={str(value).strip()}" for key, value in group.items()) if len(group) > 1 else str(
        next(iter(group.values()))).strip() or f"record-{order}"


def _record(name: str, group: dict[str, Any], frame: pl.DataFrame, config: TimeDomainConfig) -> tuple[pl.DataFrame | None, dict]:
    """One record's spectrum and its report entry (the spectrum is None, with the reason, when it cannot be computed)."""
    t = frame[config.time_column].cast(pl.Float64, strict=False).to_numpy()
    i = frame[config.current_column].cast(pl.Float64, strict=False).to_numpy() * config.current_scale
    v = frame[config.voltage_column].cast(pl.Float64, strict=False).to_numpy() * config.voltage_scale
    entry: dict[str, Any] = {"spectrum_id": name, "source_group": group, "rows": int(frame.height), "status": "computed",
                             "reason": None}

    def refuse(reason: str) -> tuple[None, dict]:
        entry.update(status="not_computable", reason=reason)
        return None, entry

    finite = np.isfinite(t) & np.isfinite(i) & np.isfinite(v)
    if not finite.all():
        return refuse(f"{int((~finite).sum())} rows without a finite time, current or voltage")
    if t.size < 4:
        return refuse("fewer than four samples")
    dt_all = np.diff(t)
    dt = 1.0 / config.sampling_rate_hz if config.sampling_rate_hz else float(np.median(dt_all))
    if not dt > 0 or not float(np.median(dt_all)) > 0:
        return refuse("time does not increase")
    jitter = float(np.max(np.abs(dt_all - dt)) / dt)
    entry.update(sampling_interval_s=dt, sampling_rate_hz=1 / dt, sampling_jitter_max_rel=jitter)
    if jitter > config.sampling_tolerance:
        return refuse(f"the sampling interval varies by up to {jitter:.3g} of its median (limit {config.sampling_tolerance:g}); "
                      "the record is not uniformly sampled")
    exact = 1.0 / (config.fundamental_hz * dt)
    npp = round(exact)
    entry["period_samples"] = npp
    if npp < 4 or abs(exact - npp) > 1e-6 * exact:
        return refuse(f"one period of {1 / config.fundamental_hz:g} s is {exact:.9g} samples, not a whole number "
                      "(give sampling_rate_hz when the time column is rounded)")
    available = t.size // npp
    entry["periods_available"] = int(available)
    usable = available - config.skip_periods
    if usable < 1:
        return refuse(f"{available} whole period(s) in the record, {config.skip_periods} to skip")
    used = min(usable, config.periods) if config.periods else usable
    if config.periods and usable < config.periods:
        entry["note"] = f"{usable} whole period(s) after skipping, fewer than the {config.periods} asked for; all are used"
    stop = (config.skip_periods + usable) * npp            # the last whole period that is available
    start = stop - used * npp
    i_w, v_w, t_w = i[start:stop], v[start:stop], t[start:stop]
    entry.update(periods_used=int(used), periods_skipped=int(config.skip_periods), window_start_time_s=float(t_w[0]),
                 window_end_time_s=float(t_w[-1] + dt), detrend=config.detrend,
                 dc_current_a=float(i_w.mean()), excitation_rms_a=float(i_w.std()))
    n = np.arange(i_w.size, dtype=float)
    if config.detrend == "linear":
        ci, cv = np.polyfit(n, i_w, 1), np.polyfit(n, v_w, 1)
        i_w = i_w - np.polyval(ci, n)
        v_w = v_w - np.polyval(cv, n)
        entry.update(removed_current_slope_a_per_s=float(ci[0] / dt), removed_voltage_slope_v_per_s=float(cv[0] / dt))
    else:
        cv = np.polyfit(n, v_w, 1)
        entry["voltage_slope_v_per_s"] = float(cv[0] / dt)   # reported, not removed
    current = np.fft.rfft(i_w.reshape(used, npp), axis=1)
    voltage = np.fft.rfft(v_w.reshape(used, npp), axis=1)
    mean_i, mean_v = current.mean(axis=0), voltage.mean(axis=0)
    lines = np.arange(mean_i.size)
    magnitude = np.abs(mean_i)
    if config.excited_harmonics is not None:
        excited = np.array(sorted({int(k) for k in config.excited_harmonics}), dtype=int)
        if excited.max() >= mean_i.size:
            return refuse(f"excited harmonic {int(excited.max())} lies above the Nyquist frequency of the record")
        basis = "declared"
    else:
        candidates = lines[1:]
        excited = candidates[magnitude[1:] > config.detection_ratio * magnitude[1:].max()] if magnitude[1:].max() > 0 else []
        basis = f"detected: |I(k)| above {config.detection_ratio:g} of the largest line"
        if len(excited) == 0:
            return refuse("no excited line found in the current")
    entry.update(excited_harmonics_basis=basis, excited_line_count=len(excited),
                 frequency_min_hz=float(excited.min() * config.fundamental_hz),
                 frequency_max_hz=float(excited.max() * config.fundamental_hz))
    if config.excited_harmonics is None:
        entry["excited_harmonics"] = [int(k) for k in excited]
    if np.any(magnitude[excited] == 0):
        return refuse("a declared excited line carries no current")
    z = mean_v[excited] / mean_i[excited]
    if used >= 2:
        scale = used * (used - 1)
        s_v = (np.abs(voltage - mean_v) ** 2).sum(axis=0)[excited] / scale
        s_i = (np.abs(current - mean_i) ** 2).sum(axis=0)[excited] / scale
        s_vi = ((voltage - mean_v) * np.conj(current - mean_i)).sum(axis=0)[excited] / scale
        var = np.abs(z) ** 2 * (s_v / np.abs(mean_v[excited]) ** 2 + s_i / np.abs(mean_i[excited]) ** 2
                                - 2 * np.real(s_vi / (mean_v[excited] * np.conj(mean_i[excited]))))
        sigma = np.sqrt(np.clip(var, 0.0, None))
    else:
        sigma = np.full(len(excited), np.nan)
        entry["sigma_note"] = "one period: no scatter between periods, so no standard deviation"
    in_band = (lines >= 1) & (lines <= excited.max())
    others = in_band.copy()
    others[excited] = False
    level = float(np.median(np.abs(mean_v[excited])))
    if others.any():
        odd, even = others & (lines % 2 == 1), others & (lines % 2 == 0)
        floor = float(np.median(np.abs(mean_v[others])))
        entry.update(voltage_noise_floor_v=floor / npp * 2, median_excited_voltage_v=level / npp * 2,
                     snr_voltage_median=_finite(level / floor) if floor > 0 else None,
                     odd_nonexcited_to_excited=_finite(float(np.median(np.abs(mean_v[odd]))) / level) if odd.any() and level > 0 else None,
                     even_nonexcited_to_excited=_finite(float(np.median(np.abs(mean_v[even]))) / level) if even.any() and level > 0 else None)
    else:
        entry["note_lines"] = "every line up to the highest excited one is excited: noise and distortion cannot be estimated"
    table = pl.DataFrame({
        "Spectrum_ID": [name] * len(excited),
        "Frequency_Hz": (excited * config.fundamental_hz).astype(float),
        "Zre_exp_Ohm": z.real,
        "Zim_exp_Ohm": z.imag,
        "sigma_Z_Ohm": sigma,
        "Current_amplitude_A": np.abs(mean_i[excited]) / npp * 2,
        "Voltage_amplitude_V": np.abs(mean_v[excited]) / npp * 2,
        "harmonic": excited.astype(np.int64),
    })
    return table, entry


class NoSpectrumComputed(ValueError):
    """No record of the input gave a spectrum. ``report`` is the time-domain report with each record's reason;
    ``analyze_eis_time_domain`` writes it before raising and sets ``report_path``."""

    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report
        self.report_path: Path | None = None


def spectra_from_records(frame: pl.DataFrame, config: TimeDomainConfig) -> tuple[pl.DataFrame, dict]:
    """The spectra of every record of ``frame`` as one table, and the report (``bfl.eis-time-domain/0.1``)."""
    missing = [c for c in (config.time_column, config.current_column, config.voltage_column, *config.group_columns)
               if c not in frame.columns]
    if missing:
        raise ValueError(f"columns {missing} are not in the table; give them (time_column, current_column, voltage_column, "
                         f"group_columns); it has {frame.columns}")
    groups = frame.partition_by(list(config.group_columns), maintain_order=True) if config.group_columns else [frame]
    tables, records = [], []
    names: set[str] = set()
    for order, part in enumerate(groups, start=1):
        group = {c: part[c][0] for c in config.group_columns}
        group = {k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v)) for k, v in group.items()}
        name = _name(group, order)
        if name in names:
            raise ValueError(f"two records are both named {name!r}")
        names.add(name)
        table, entry = _record(name, group, part, config)
        records.append(entry)
        if table is not None:
            tables.append(table)
    report = {
        "schema_version": SCHEMA_VERSION,
        "method": "period-averaged DFT ratio at the excited harmonics (Hallemans et al., Eq. 9; Appendix B for sigma_Z)",
        "settings": {
            "fundamental_hz": config.fundamental_hz, "periods": config.periods, "skip_periods": config.skip_periods,
            "excited_harmonics": list(config.excited_harmonics) if config.excited_harmonics is not None else None,
            "detection_ratio": config.detection_ratio, "detrend": config.detrend, "sampling_tolerance": config.sampling_tolerance,
            "sampling_rate_hz": config.sampling_rate_hz,
            "columns": {"time": config.time_column, "current": config.current_column, "voltage": config.voltage_column},
            "group_columns": list(config.group_columns), "current_scale": config.current_scale, "voltage_scale": config.voltage_scale,
        },
        "records": records,
        "computed": sum(1 for r in records if r["status"] == "computed"),
        "not_computable": sum(1 for r in records if r["status"] != "computed"),
    }
    if not tables:
        reasons = "; ".join(f"{r['spectrum_id']}: {r['reason']}" for r in records)
        raise NoSpectrumComputed(f"no spectrum could be computed ({reasons})", report)
    return pl.concat(tables, how="vertical"), report


def excited_from_reference(signal: Sequence[float], ratio: float = 1e-6) -> list[int]:
    """The excited harmonic indices of one period of a reference excitation (the generator's waveform): the lines
    whose magnitude exceeds ``ratio`` of the largest."""
    spectrum = np.abs(np.fft.rfft(np.asarray(signal, dtype=float)))
    return [int(k) for k in np.flatnonzero(spectrum > ratio * spectrum.max()) if k > 0]

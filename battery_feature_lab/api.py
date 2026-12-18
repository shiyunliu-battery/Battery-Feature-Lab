"""Public time-series and spectrum analysis entry points."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from battery_feature_lab.analysis.compiler import compile_analysis
from battery_feature_lab.analysis.schema import AnalysisConfig, AnalysisResult
from battery_feature_lab.identification import IdentificationSettings


def analyze(
    input_path: str | Path,
    output_dir: str | Path = "bfl_outputs",
    *,
    input_adapter: str = "auto",
    cell_id: str | None = None,
    nominal_capacity_ah: float | None = None,
    representative_cycle: int | None = None,
    run_ica: bool = False,
    run_dva: bool = False,
    declared_protocol_name: str | None = None,
    formation_cycles_to_exclude: int = 1,
    reference_window_size: int = 4,
    relaxation_checkpoints_s: tuple[float, ...] = (10.0, 30.0, 60.0, 300.0, 600.0, 1800.0),
    voltage_column: str | None = None,
    temperature_column: str | None = None,
    analysis_policy: Mapping[str, float] | None = None,
    rest_current_threshold_a: float = 1e-4,
    voltage_limits_v: tuple[float, float] | None = None,
    cycle_summary: str | Path | None = None,
    programme_settings: IdentificationSettings | None = None,
) -> AnalysisResult:
    """Analyze a supported cycler file and write the machine-readable BFL contract.

    Request incremental capacity with `run_ica=True` and differential voltage with
    `run_dva=True`. Both are off by default and retain their eligibility checks.

    Supply programme_settings=IdentificationSettings() to return the programme
    view in memory as result.programme. This uses the time-ordered analysis
    frame and the same settings as identify(). It does not change the artifacts.

    ``rest_current_threshold_a`` is the largest current magnitude treated as rest. Without a source
    step-type column, phase segments are cut where the current crosses it, so a file whose rest current
    reads a few milliamps (a large cell on a high-range channel) needs a larger value than the default,
    or every crossing of the noise starts a new segment.
    """

    config = AnalysisConfig(
        output_dir=Path(output_dir),
        input_adapter=input_adapter,
        cell_id=cell_id,
        nominal_capacity_ah=nominal_capacity_ah,
        representative_cycle=representative_cycle,
        run_ica=run_ica,
        run_dva=run_dva,
        declared_protocol_name=declared_protocol_name,
        formation_cycles_to_exclude=formation_cycles_to_exclude,
        reference_window_size=reference_window_size,
        relaxation_checkpoints_s=relaxation_checkpoints_s,
        voltage_column=voltage_column,
        temperature_column=temperature_column,
        analysis_policy=dict(analysis_policy or {}),
        rest_current_threshold_a=rest_current_threshold_a,
        voltage_limits_v=voltage_limits_v,
    )
    return compile_analysis(
        Path(input_path), config, cycle_summary=Path(cycle_summary) if cycle_summary is not None else None,
        programme_settings=programme_settings,
    )


def analyze_cycle_summary(
    input_path: str | Path,
    output_path: str | Path,
    *,
    cell_id: str | None = None,
) -> Path:
    """Write the reported cycle records for a workbook without sample-level data.

    A BDS cycle-summary Parquet table can be supplied for an explicitly mapped source.
    """
    from battery_feature_lab.analysis.cycle_capacity import (
        load_reported_cycles,
        reported_cycle_records,
    )
    from battery_feature_lab.analysis.writer import sha256_file, write_json

    source = Path(input_path)
    summary = load_reported_cycles(source, source if source.suffix.lower() == ".parquet" else None)
    if summary is None:
        raise ValueError("No native cycle worksheet. Use BDS read_cycle_summary (with a mapping if needed).")
    target = Path(output_path)
    if source.resolve() == target.resolve():
        raise ValueError("The output must be separate from the source cycle summary.")
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, {
        "source": {"file": source.name, "sha256": sha256_file(source)},
        "records": reported_cycle_records(summary, cell_id or source.stem),
    })
    return target


def analyze_eis(
    input_path: str | Path,
    output_dir: str | Path = "bfl_eis_outputs",
    *,
    sheet: str | int | None = None,
    single_spectrum: bool = False,
    group_columns: tuple[str, ...] = (),
    columns: Mapping[str, str] | None = None,
    phase_unit: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    metadata_path: str | Path | None = None,
    probe_frequencies_hz: tuple[float, ...] = (1.0, 10.0, 1000.0),
    run_kk: bool = True,
    run_fit: bool = True,
    fit_options: Mapping[str, Any] | None = None,
    kk_options: Mapping[str, Any] | None = None,
    minimum_provider_points: int = 12,
    kk_residual_limit: float = 0.05,
    fit_nrmse_limit: float = 0.05,
    comparison_pairs: tuple[tuple[str, str], ...] = (),
    comparison_kind: str = "repeat",
    comparison_tolerances: Mapping[str, float] | None = None,
) -> AnalysisResult:
    """Analyze independently identified EIS spectra and write six evidence artifacts."""
    from battery_feature_lab.eis.compiler import compile_eis
    from battery_feature_lab.eis.schema import EISConfig

    metadata_artifact = {}
    if metadata_path is not None:
        from battery_feature_lab.analysis.writer import sha256_file

        if metadata is not None:
            raise ValueError("Supply metadata or metadata_path, not both")
        metadata_file = Path(metadata_path)
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        metadata_artifact = {"filename": metadata_file.name, "sha256": sha256_file(metadata_file)}

    config = EISConfig(
        output_dir=Path(output_dir), sheet=sheet, single_spectrum=single_spectrum,
        group_columns=tuple(group_columns), columns=dict(columns or {}), phase_unit=phase_unit,
        metadata=dict(metadata or {}), metadata_artifact=metadata_artifact,
        probe_frequencies_hz=tuple(probe_frequencies_hz),
        run_kk=run_kk, run_fit=run_fit, fit_options=dict(fit_options or {}),
        kk_options=dict(kk_options or {}), minimum_provider_points=minimum_provider_points,
        kk_residual_limit=kk_residual_limit, fit_nrmse_limit=fit_nrmse_limit,
        comparison_pairs=tuple(comparison_pairs), comparison_kind=comparison_kind,
        comparison_tolerances=dict(comparison_tolerances or {}),
    )
    return compile_eis(Path(input_path), config)


@dataclass(frozen=True)
class TimeDomainResult:
    """What :func:`analyze_eis_time_domain` wrote: the computed spectra, their report and the EIS analysis of them."""

    spectra_path: Path
    report_path: Path
    eis: AnalysisResult

    @property
    def files(self) -> tuple[Path, ...]:
        return (self.spectra_path, self.report_path, *self.eis.files)


def analyze_eis_time_domain(
    input_path: str | Path,
    output_dir: str | Path = "bfl_eis_outputs",
    *,
    fundamental_hz: float,
    periods: int | None = None,
    skip_periods: int = 0,
    excited_harmonics: tuple[int, ...] | None = None,
    detection_ratio: float = 1e-2,
    detrend: str = "none",
    sampling_rate_hz: float | None = None,
    sampling_tolerance: float = 1e-3,
    time_column: str = "test_time_s",
    current_column: str = "current_a",
    voltage_column: str = "voltage_v",
    group_columns: tuple[str, ...] = (),
    current_scale: float = 1.0,
    voltage_scale: float = 1.0,
    sheet: str | int | None = None,
    **eis_options: Any,
) -> TimeDomainResult:
    """Compute impedance spectra from time-domain records of a periodic excitation, then analyze them as EIS.

    Each record (all rows, or the rows of one value of ``group_columns``) is cut into whole periods of
    ``1 / fundamental_hz``; the impedance at each excited harmonic is the ratio of the period-averaged voltage
    and current spectra, with its standard deviation from two or more periods (see ``battery_feature_lab.eis.
    timedomain``). The spectra are written as ``time_domain_spectra.csv`` (one row per excited line,
    ``Spectrum_ID`` naming the record) with ``time_domain_report.json`` (each record's settings and diagnostics,
    and the digests of the input and the table), and passed to :func:`analyze_eis` with ``eis_options`` (Lin-KK,
    circuit fits, metadata, comparisons), which writes its six artifacts beside them.
    """
    import tempfile

    from battery_data_steward.io import read_table_with_metadata

    from battery_feature_lab.analysis.writer import artifact_reference, sha256_file, write_json
    from battery_feature_lab.eis.timedomain import (
        NoSpectrumComputed,
        TimeDomainConfig,
        spectra_from_records,
    )

    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    if "group_columns" in eis_options or "single_spectrum" in eis_options:
        raise ValueError("the spectra are named by Spectrum_ID; group_columns names the time-domain records")
    config = TimeDomainConfig(
        fundamental_hz=fundamental_hz, periods=periods, skip_periods=skip_periods,
        excited_harmonics=tuple(excited_harmonics) if excited_harmonics is not None else None,
        detection_ratio=detection_ratio, detrend=detrend, sampling_rate_hz=sampling_rate_hz,
        sampling_tolerance=sampling_tolerance, time_column=time_column, current_column=current_column,
        voltage_column=voltage_column, group_columns=tuple(group_columns), current_scale=current_scale,
        voltage_scale=voltage_scale,
    )
    source = Path(input_path)
    read = read_table_with_metadata(source, options={"sheet": sheet})
    try:
        table, report = spectra_from_records(read.data, config)
    except NoSpectrumComputed as exc:   # no record gave a spectrum: write the report that says why, then raise
        exc.report["input"] = {"file": artifact_reference(source), "sha256": sha256_file(source)}
        exc.report["spectra"] = None
        output.mkdir(parents=True, exist_ok=True)
        exc.report_path = output / "time_domain_report.json"
        write_json(exc.report_path, exc.report)
        raise
    with tempfile.TemporaryDirectory() as staging:
        spectra = Path(staging) / "time_domain_spectra.csv"
        table.write_csv(spectra)
        result = analyze_eis(spectra, output, **eis_options)
        final = output / spectra.name
        final.write_bytes(spectra.read_bytes())
    report["input"] = {"file": artifact_reference(source), "sha256": sha256_file(source)}
    report["spectra"] = {"file": final.name, "sha256": sha256_file(final), "rows": table.height}
    report_path = output / "time_domain_report.json"
    write_json(report_path, report)
    return TimeDomainResult(spectra_path=final, report_path=report_path, eis=result)

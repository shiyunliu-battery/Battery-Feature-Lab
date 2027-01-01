"""BDS-backed EIS intake with explicit spectrum identity and row provenance."""

from __future__ import annotations

import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import bds
import numpy as np
import polars as pl
from battery_data_steward.eis import normalize_eis_frame, validate_eis
from battery_data_steward.io import read_table_with_metadata

from battery_feature_lab.analysis.writer import canonical_sha256
from battery_feature_lab.bds_provider import bds_distribution
from battery_feature_lab.eis.schema import CONDITION_UNITS, EISConfig

ALIASES = {
    "frequency": ("Frequency_Hz", "Frequency (Hz)", "freq/Hz", "Frequency/Hz"),
    "real": ("Zre_exp_Ohm", "Zreal_Ohm", "Real_Ohm", "Re(Z)/Ohm", "R(ohm)"),
    "imaginary": (
        "Zim_exp_Ohm",
        "Zimag_Ohm",
        "Imag_Ohm",
        "Im(Z)/Ohm",
        "-Im(Z)/Ohm",
        "-Zim_exp_Ohm",
        "X(ohm)",
    ),
    "magnitude": ("Zmod_Ohm", "Zmod", "|Z|/Ohm", "Magnitude_Ohm"),
    "phase": (
        "Phase_exp_deg",
        "Phase (deg)",
        "Phase_deg",
        "Phase_rad",
        "Zphase_deg",
        "Phase",
        "Zphz",
    ),
}
# The columns BDS computes in every EIS table it writes, beside the tester's own.
BDS_COLUMNS = {
    "frequency": "Frequency_Hz",
    "real": "Zre_exp_Ohm",
    "imaginary": "Zim_exp_Ohm",
    "phase": "Phase_exp_deg",
}
CONDITION_COLUMNS = {
    "cell_id": ("Cell_ID", "Cell ID"),
    "temperature_deg_c": ("Temperature_degC", "Temperature (degC)", "Temperature_C"),
    "soc_fraction": ("SOC_fraction", "SOC / 1"),
    "rest_time_s": ("Rest_Time_s",),
    "ac_amplitude_v": ("AC_Amplitude_V",),
    "ac_amplitude_a": ("AC_Amplitude_A",),
    "dc_voltage_v": ("DC_Voltage_V",),
    "dc_current_a": ("DC_Current_A",),
    "instrument": ("Instrument",),
    "protocol_id": ("Protocol_ID",),
    "cycle_index": ("Cycle_Index",),
    "sequence_index": ("Sequence_Index",),
    "elapsed_time_s": ("Elapsed_Time_s",),
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9-]", "", name.lower())


def pick(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    matches = [c for c in columns if _slug(c) in {_slug(a) for a in aliases}]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous EIS columns: {matches}; supply an explicit mapping")
    return matches[0] if matches else None


def pick_imaginary(raw: pl.DataFrame, aliases: tuple[str, ...]) -> str | None:
    """Pick the imaginary-part column, accepting a column recorded beside its negation.

    BDS EIS tables carry both ``Zim_exp_Ohm`` and ``-Zim_exp_Ohm``, and instruments can export
    ``Im(Z)`` beside ``-Im(Z)``. Such a pair is one quantity rather than an ambiguity when every
    row agrees after the sign change; the unsigned column is then used. A disagreeing pair, or
    any other multiple match, still requires an explicit mapping.
    """
    names = {_slug(a) for a in aliases}
    matches = [c for c in raw.columns if _slug(c) in names]
    negated = [c for c in matches if c.strip().startswith("-")]
    plain = [c for c in matches if not c.strip().startswith("-")]
    if not (
        len(plain) == 1
        and len(negated) == 1
        and _slug(negated[0].strip()[1:]) == _slug(plain[0])
    ):
        return pick(raw.columns, aliases)
    values = np.array([_number(x) for x in raw[plain[0]]])
    negated_values = np.array([_number(x) for x in raw[negated[0]]])
    finite = np.isfinite(values)
    if not np.array_equal(finite, np.isfinite(negated_values)) or not np.allclose(
        values[finite], -negated_values[finite], rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            f"EIS columns {plain[0]!r} and {negated[0]!r} disagree after the sign change; "
            "supply an explicit mapping"
        )
    return plain[0]


def source_columns(raw: pl.DataFrame) -> dict[str, str | None]:
    """The column of each quantity by its name. In a table BDS wrote, its own columns count and not the tester's
    beside them (the phase ``Zphz`` of Gamry and Arbin exports next to ``Phase_exp_deg``)."""
    written_by_bds = set(BDS_COLUMNS.values()) <= set(raw.columns)
    return {
        name: pick_imaginary(raw, aliases)
        if name == "imaginary"
        else BDS_COLUMNS[name]
        if written_by_bds and name in BDS_COLUMNS
        else pick(raw.columns, aliases)
        for name, aliases in ALIASES.items()
    }


def _is_complete(columns: dict[str, str | None]) -> bool:
    return bool(
        columns["frequency"]
        and ((columns["real"] and columns["imaginary"]) or (columns["magnitude"] and columns["phase"]))
    )


def vendor_columns(source: Any, sheet: str | int | None) -> tuple[dict[str, str | None], bool] | None:
    """The columns BDS reads as the spectrum of a tester export, and whether the imaginary one holds -Im(Z).

    Vendor column names belong to BDS, which reports its choice in the ``eis-source`` record. None when BDS does not
    read the file as a spectrum. Refused when a unit is BDS's assumption and not in the header, or when one
    column would serve as both parts of the impedance.
    """
    with tempfile.TemporaryDirectory() as folder:
        try:
            report = bds.convert_eis(source, Path(folder) / "spectrum.csv", sheet=sheet)
        except bds.BatteryDataStewardError:
            return None
    found = next((i.details for i in report.issues if i.code == "eis-source" and i.details), None)
    if found is None:
        return None
    columns = found["columns"]
    if columns.get("real") and columns.get("real") == columns.get("imaginary"):
        # complex values in one column, or the modulus, which BDS up to 0.7.18 took for both parts of "Z'" and "Z''"
        raise ValueError(
            f"BDS {bds_distribution()[1]} reads the real and the imaginary part from one column, "
            f"{columns['real']!r}. Declare the columns of the two parts, or write them to separate columns."
        )
    assumed = [
        quantity
        for quantity in ("frequency", "impedance")
        if found.get(f"{quantity}_unit_source") != "header"
    ]
    if assumed:
        raise ValueError(
            f"BDS reads the spectrum from {columns}, but the headers name no unit for {' and '.join(assumed)}. "
            "If they are in Hz and Ohm, declare these columns, or analyse the table bds.convert_eis writes."
        )
    return dict.fromkeys(ALIASES) | columns, found.get("imaginary_stored_as") == "-Im(Z)"


def _number(value: Any) -> float:
    try:
        return float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return float("nan")


def _conditions(group: pl.DataFrame, declared: dict[str, Any]) -> dict[str, Any]:
    if set(declared) - set(CONDITION_UNITS):
        raise ValueError(
            f"Unknown declared EIS conditions: {sorted(set(declared) - set(CONDITION_UNITS))}"
        )
    result = {}
    for name, unit in CONDITION_UNITS.items():
        column = pick(group.columns, CONDITION_COLUMNS[name])
        values = (
            [
                v
                for v in group[column].drop_nulls().unique().to_list()
                if not isinstance(v, str) or v.strip()
            ]
            if column
            else []
        )
        # An instrument can log a temperature at every point. The readings are recorded, never judged.
        readings = {}
        if name == "temperature_deg_c" and len(values) > 1:
            measured = [x for x in map(_number, group[column]) if math.isfinite(x)]
            if measured:
                values = [float(np.median(measured))]
                readings = {
                    "median": values[0],
                    "minimum": min(measured),
                    "maximum": max(measured),
                    "points": len(measured),
                    "source": column,
                }
        if len(values) > 1:
            raise ValueError(f"Condition {name} varies within a spectrum; split the measurements")
        source_value = values[0] if values else None
        value = declared.get(name, source_value)
        if (
            name in declared
            and source_value is not None
            and not readings
            and str(value) != str(source_value)
            and (unit is None or _number(value) != _number(source_value))
        ):
            raise ValueError(f"Declared {name} conflicts with the source column")
        if value is not None and unit is not None:
            value = _number(value)
            if not math.isfinite(value):
                raise ValueError(f"Condition {name} must be finite")
            if name == "soc_fraction" and not 0 <= value <= 1:
                raise ValueError("soc_fraction must be between zero and one")
            if (
                name in {"rest_time_s", "ac_amplitude_v", "ac_amplitude_a", "elapsed_time_s"}
                and value < 0
            ):
                raise ValueError(f"Condition {name} must be non-negative")
        if value is not None and unit is None:
            value = str(value)
            if not value.strip():
                raise ValueError(f"Declared {name} must not be blank")
        result[name] = {
            "value": value,
            "unit": unit,
            "status": "declared"
            if name in declared
            else "reported"
            if value is not None
            else "not_reported",
            "source": "metadata"
            if name in declared
            else f"median of {column}"
            if readings
            else column,
            **({"readings": readings} if readings else {}),
        }
    return result


def _json_value(value: Any) -> Any:
    """A source cell as JSON: text, a finite number or a boolean as it is; anything else as text."""
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else str(value)
    return str(value)


def read_spectra(source, config: EISConfig):
    bds_distribution()
    read = read_table_with_metadata(source, options={"sheet": config.sheet, "excel_sheets": "eis"})
    raw = read.data
    if "measurement_source_row" in raw.columns:
        raise ValueError("Input uses reserved column measurement_source_row")
    raw = raw.with_row_index("measurement_source_row")
    if not raw.height:
        raise ValueError("EIS source has no measurement rows")
    spectrum_column = pick(raw.columns, ("Spectrum_ID", "Measurement_ID", "Sweep_ID"))
    cell_column = pick(raw.columns, CONDITION_COLUMNS["cell_id"])
    group_columns = list(config.group_columns)
    if not group_columns and spectrum_column:
        group_columns = [c for c in (cell_column, spectrum_column) if c]
    if not group_columns and not config.single_spectrum:
        raise ValueError(
            "Spectrum identity is absent; supply group_columns or declare single_spectrum=True"
        )
    for name in group_columns:
        if (
            name not in raw.columns
            or raw[name].null_count()
            or any(isinstance(v, str) and not v.strip() for v in raw[name])
        ):
            raise ValueError(f"Missing or incomplete spectrum grouping column: {name}")
    groups = raw.partition_by(group_columns, maintain_order=True) if group_columns else [raw]
    if config.single_spectrum and len(groups) != 1:
        raise ValueError("single_spectrum declaration conflicts with multiple source spectra")
    if any(c not in raw.columns for c in config.columns.values()):
        raise ValueError("Explicit EIS column mapping names an absent column")
    column_map = {
        name: config.columns.get(name) or column for name, column in source_columns(raw).items()
    }
    column_source = "declared" if config.columns else "name"
    negative_imaginary = (column_map["imaginary"] or "").strip().startswith("-")
    if (
        not config.columns
        and not _is_complete(column_map)
        and (vendor := vendor_columns(source, config.sheet))
        and {c for c in vendor[0].values() if c} <= set(raw.columns)
    ):
        column_map, negative_imaginary = vendor
        column_source = "bds"
    for name in ("frequency", "real", "imaginary", "magnitude"):
        header = _slug(column_map[name] or "")
        if any(token in header for token in ("khz", "mhz", "mohm", "kohm")):
            raise ValueError(
                "EIS column mappings require Hz and Ohm; convert non-canonical units explicitly"
            )
    if column_map["frequency"] is None:
        raise ValueError("Declare the frequency column in Hz")
    polar = column_map["real"] is None or column_map["imaginary"] is None
    phase_unit = config.phase_unit
    negative_phase = polar and (column_map["phase"] or "").strip().startswith(("-", "−"))
    if polar:
        if not column_map["magnitude"] or not column_map["phase"]:
            raise ValueError("EIS needs real/imaginary columns or magnitude/phase columns")
        phase_name = column_map["phase"].lower()
        header_unit = "deg" if "deg" in phase_name or "°" in phase_name else "rad" if "rad" in phase_name else None
        if phase_unit and header_unit and phase_unit != header_unit:
            raise ValueError("Declared phase unit conflicts with the source header")
        phase_unit = phase_unit or header_unit
        if phase_unit is None:
            raise ValueError(
                "Magnitude/phase data require an explicit phase_unit; values are never used to guess units"
            )
    ids = [
        str(g[spectrum_column][0])
        if spectrum_column
        else "single"
        if not group_columns
        else "spectrum-" + canonical_sha256({c: g[c][0] for c in group_columns})[:12]
        for g in groups
    ]
    id_counts = Counter(ids)
    uids = [
        canonical_sha256({"spectrum_id": name, "group": {c: g[c][0] for c in group_columns}})[:16]
        for g, name in zip(groups, ids, strict=True)
    ]
    overrides = config.metadata.get("spectra", {})
    if set(overrides) - set(ids) - set(uids):
        raise ValueError("Metadata names a spectrum absent from the source")
    if any(not isinstance(value, dict) for value in overrides.values()):
        raise TypeError("Per-spectrum metadata must be an object")
    spectra, frames, audits = [], [], []
    for group, spectrum_id, uid in zip(groups, ids, uids, strict=True):
        declared = dict(config.metadata.get("defaults", {}))
        if spectrum_id in overrides and id_counts[spectrum_id] > 1:
            raise ValueError("Metadata spectrum ID is ambiguous across cells; use spectrum_uid")
        declared.update(overrides.get(uid, overrides.get(spectrum_id, {})))
        conditions = _conditions(group, declared)
        f = np.array([_number(x) for x in group[column_map["frequency"]]])
        if polar:
            magnitude = np.array([_number(x) for x in group[column_map["magnitude"]]])
            angle = np.array([_number(x) for x in group[column_map["phase"]]])
            angle = np.deg2rad(angle) if phase_unit == "deg" else angle
            if negative_phase:
                angle = -angle
            real, imag = magnitude * np.cos(angle), magnitude * np.sin(angle)
            bad_magnitude = magnitude < 0
        else:
            real = np.array([_number(x) for x in group[column_map["real"]]])
            imag = np.array([_number(x) for x in group[column_map["imaginary"]]])
            if negative_imaginary:
                imag = -imag
            bad_magnitude = np.zeros(len(f), dtype=bool)
        valid = np.isfinite(f) & (f > 0) & np.isfinite(real) & np.isfinite(imag) & ~bad_magnitude
        staged = group.with_columns(
            pl.Series("Frequency_Hz", f),
            pl.Series("Zre_exp_Ohm", real),
            pl.Series("Zim_exp_Ohm", imag),
        ).filter(pl.Series(valid))
        if staged.height:
            normalized = normalize_eis_frame(staged)
            validation = validate_eis(normalized).to_dict()
        else:
            normalized = pl.DataFrame(
                schema={
                    "Frequency_Hz": pl.Float64,
                    "Zre_exp_Ohm": pl.Float64,
                    "Zim_exp_Ohm": pl.Float64,
                    "measurement_source_row": pl.UInt32,
                }
            )
            validation = {"valid": False, "reason": "no_valid_measurement_points"}
        retained = set(normalized["measurement_source_row"].to_list())
        dropped = [
            {
                "source_row": int(row),
                "reason": "negative_magnitude"
                if bad_magnitude[i]
                else "non_positive_frequency"
                if math.isfinite(f[i]) and f[i] <= 0
                else "invalid_numeric_point",
            }
            for i, row in enumerate(group["measurement_source_row"])
            if row not in retained
        ]
        if len(retained) + len(dropped) != group.height:
            raise RuntimeError("EIS row accounting failed")
        normalized = normalized.select(
            "Frequency_Hz", "Zre_exp_Ohm", "Zim_exp_Ohm", "measurement_source_row"
        )
        normalized = normalized.with_columns(pl.lit(uid).alias("spectrum_uid"))
        frames.append(normalized)
        spectra.append(
            {
                "spectrum_uid": uid,
                "spectrum_id": spectrum_id,
                "conditions": conditions,
                "frame": normalized,
                "source_rows": group["measurement_source_row"].to_list(),
            }
        )
        audits.append(
            {
                "spectrum_uid": uid,
                # the values of the grouping columns that name this spectrum in the source
                "source_group": {c: _json_value(group[c][0]) for c in group_columns},
                "input_rows": group.height,
                "retained_rows": len(retained),
                "excluded_rows": dropped,
                "bds_validation": validation,
            }
        )
    table = pl.concat(frames, how="vertical_relaxed")
    reader_metadata = {
        k: v
        for k, v in read.metadata.items()
        if k in {"sheet_name", "header_row", "encoding", "delimiter", "format"}
    }
    report = {
        "schema_version": "bfl.eis-intake/0.1",
        "provider": bds_distribution()[0],
        "provider_version": bds_distribution()[1],
        "reader_metadata": reader_metadata,
        "group_columns": group_columns,
        "single_spectrum_declared": config.single_spectrum,
        "columns": column_map,
        "columns_identified_by": column_source,
        "phase_unit": phase_unit,
        "polar_conversion": polar,
        "imaginary_sign_flipped": not polar and negative_imaginary,
        "row_index_basis": "zero_based_BDS_parsed_table",
        "input_rows": raw.height,
        "retained_rows": table.height,
        "spectra": audits,
    }
    return spectra, table, report

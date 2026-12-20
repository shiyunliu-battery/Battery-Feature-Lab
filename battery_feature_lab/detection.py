"""File-level evidence from programme segments and full-run records."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .identification import Segment, sig


def _window(segments: list[Segment]) -> tuple[float, float]:
    lows = [s.v_min for s in segments if np.isfinite(s.v_min)]
    highs = [s.v_max for s in segments if np.isfinite(s.v_max)]
    return (min(lows), max(highs)) if lows and highs else (float("nan"), float("nan"))


def _full(
    seg: Segment, window: tuple[float, float], nominal: float | None, fraction: float
) -> bool:
    if seg.mode not in ("charge", "discharge") or seg.control == "CV":
        return False
    if nominal and seg.charge_Ah is not None and abs(seg.charge_Ah) >= fraction * nominal:
        return True  # a charge left partly unintegrated can only be larger
    if nominal and seg.charge_Ah is not None and not seg.uncovered_s:
        return False  # complete, and smaller than the threshold
    # no nominal capacity, or a charge with time left out: it cannot show a discharge was small; the window decides
    low, high = window
    span = high - low
    return span > 0 and (seg.v_max - seg.v_min) >= fraction * span


def test_structure(records: Sequence[dict]) -> dict[str, list[str]] | None:
    """Read authoritative block IDs, distinguishing older evidence from an empty finding."""
    if not any(r.get("record_type") == "operation.soc_basis" for r in records):
        return None
    types = {"operation.gitt": "gitt", "operation.low_rate_run": "pseudo-ocv"}
    found = {kind: [] for kind in ("hppc", "gitt", "pseudo-ocv")}
    for record in records:
        record_type = record.get("record_type")
        kind = types.get(record_type)
        if (
            record_type == "operation.pulse_block"
            and record.get("attributes", {}).get("kind") == "hppc_like"
        ):
            kind = "hppc"
        if kind:
            found[kind].append(record["record_id"])
    return found


def _amps(value: float) -> str:
    return f"{abs(value):g}A"


def detect_tests(
    segments: list[Segment],
    *,
    detectors: Mapping[str, dict],
    current_label: Callable[[float], str] = _amps,
    pulse_max_s: float = 60.0,
    nominal_capacity_ah: float | None = None,
    data_kind: str | None = None,
    structure_records: Mapping[str, list[str]] | None = None,
) -> list[dict]:
    """Apply ordered detector rules to programme segments.

    The caller supplies the dataset's grouping of current levels and thresholds.
    Authoritative full-run records (including an empty block list) supersede
    proposal rules. Never turn a file name or a short step into HPPC or GITT.
    """

    def by_current(sweeps: list[Segment]) -> list[str]:
        ordered = sorted(sweeps, key=lambda s: abs(s.current_A))
        return list(dict.fromkeys(current_label(s.current_A) for s in ordered))

    window = _window(segments)
    nominal = nominal_capacity_ah
    found = []
    bfl_types = structure_records or {}
    for type_id, d in detectors.items():
        kind = d["kind"]
        evidence = None
        if type_id in bfl_types:
            records = bfl_types[type_id]
            if records:
                found.append(
                    {
                        "type": type_id,
                        "detector": "bfl-test-structure",
                        "evidence": {"records": records},
                    }
                )
            continue
        if kind == "data-kind":
            if data_kind in d["kinds"]:
                evidence = {"data_kind": data_kind}
        elif kind == "bfl-test-structure":
            pass  # found only from the blocks BFL reads in the data (no fixed pulse duration), above; never from a segment
        elif kind == "dynamic":
            dyn = [s for s in segments if s.mode == "dynamic"]
            total = sum(s.duration_s for s in dyn)
            if dyn and total >= d["min_duration_s"]:
                evidence = {
                    "dynamic_segments": len(dyn),
                    "dynamic_duration_s": sig(total),
                    "rms_current_A": sig(max(abs(s.current_A) for s in dyn)),
                    "direction_changes": sum(s.sign_changes or 0 for s in dyn),
                }
        elif kind == "slow-sweep":
            slow = [
                s
                for s in segments
                if _full(s, window, nominal, d["min_window_fraction"])
                and (
                    (nominal and abs(s.current_A) <= d["max_c_rate"] * nominal)
                    or (not nominal and s.duration_s >= d["min_duration_s"])
                )
            ]
            if slow:
                evidence = {
                    "slow_full_sweeps": len(slow),
                    "currents": sorted({current_label(s.current_A) for s in slow}),
                    "basis": "C-rate from the nominal capacity"
                    if nominal
                    else "duration (no nominal capacity)",
                }
        elif kind == "repeated-cycles":
            dis = [
                s
                for s in segments
                if s.mode == "discharge" and s.duration_s > pulse_max_s and s.control != "CV"
            ]
            chg = [s for s in segments if s.mode == "charge" and s.duration_s > pulse_max_s]
            levels = {current_label(s.current_A) for s in dis}
            if min(len(dis), len(chg)) >= d["min_cycles"] and len(levels) <= d["max_levels"]:
                evidence = {
                    "discharges": len(dis),
                    "charges": len(chg),
                    "discharge_currents": sorted(levels),
                }
        elif kind == "rate-sweep":
            full = [
                s
                for s in segments
                if s.mode == "discharge" and _full(s, window, nominal, d["min_window_fraction"])
            ]
            levels = by_current(full)
            if len(levels) >= d["min_rates"]:
                evidence = {"full_discharges": len(full), "discharge_currents": levels}
        elif kind == "full-discharge":
            full = [
                s
                for s in segments
                if s.mode == "discharge" and _full(s, window, nominal, d["min_window_fraction"])
            ]
            if full:
                evidence = {
                    "full_discharges": len(full),
                    "discharge_currents": by_current(full),
                }
        elif kind == "long-rest":
            total = sum(s.duration_s for s in segments)
            rest = sum(s.duration_s for s in segments if s.mode == "rest")
            if total > 0 and total >= d["min_duration_s"] and rest >= d["min_fraction"] * total:
                evidence = {"rest_fraction": sig(rest / total), "duration_s": sig(total)}
        else:
            raise ValueError(f"test type {type_id}: unknown detector {kind!r}")
        if evidence is not None:
            found.append({"type": type_id, "detector": kind, "evidence": evidence})
    return found

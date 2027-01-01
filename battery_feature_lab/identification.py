"""Cut a time series into segments and summarise each one.

A segment is the unit a protocol is written in: a rest, a constant-current charge, a CV hold, a pulse, a
block of dynamic current. The cut uses the best evidence the file has, in this order, and says which:

    step column        the tester's step number (with the cycle number when there is one)
    step label         a per-row mode or step-type column (Maccor ``Md``, NEWARE ``Step Type``)
    current            change points of the current: a change of direction or a jump larger than a
                       fraction of the file's current scale; runs of very short segments whose current is
                       dynamic as a whole are then joined into one block (a drive cycle is one segment, not
                       five hundred; the pulses and rests of an HPPC test stay apart)

Every segment keeps the rows and source records it spans, so a reader can go straight to those rows in the
original file (as an MCAP chunk index points into the file without reading it).

This is the programme view of the measurements. One numbered CC-CV step can
cover several analytical phase or mode records. Those records keep their original
sampling and PyProBE acceptance rules. Set points here are proposals for review.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, fields

import numpy as np
import polars as pl

from .timing import (  # noqa: F401 - public clock helper
    recorded_difference,
    recorded_interval_median,
    recorded_median,
    step_clock_duration,
    step_support,
)

LABEL_COLUMNS = (
    "raw:Md",
    "raw:Step Type",
    "raw:Step_Type",
    "raw:StepType",
    "raw:Mode",
    "raw:State",
    "raw:Status",
)
CELL_TEMPERATURES = (
    "temperature_t1_deg_c",
    "temperature_deg_c",
    "cell_temperature_deg_c",
    "temperature_t2_deg_c",
)


@dataclass(frozen=True)
class IdentificationSettings:
    rest_fraction: float = 0.002  # |I| at most this fraction of the current scale is rest
    rest_floor_A: float = 0.001  # ... and never below this
    jump_fraction: float = 0.10  # current basis: a jump larger than this fraction of the scale cuts
    cc_spread: float = 0.05  # constant current: (P95 - P5) / median of |I| at most this
    cv_spread_V: float = 0.010  # constant voltage: P95 - P5 of the voltage at most this
    dynamic_sign_changes: int = (
        10  # this many changes of direction, both directions present: dynamic
    )
    dynamic_steps: int = 20  # ... or this many sample-to-sample current steps larger than
    dynamic_step_fraction: float = (
        0.05  # ... this fraction of the segment's largest current (a discharge-only drive cycle)
    )
    dynamic_short_s: float = 60.0  # current basis: segments shorter than this ...
    dynamic_min_run: int = 12  # ... this many in a row become one dynamic block
    dynamic_bridge_s: float = 120.0  # ... and two blocks this close are one block
    gap_factor: float = (
        10.0  # a time step longer than this many sampling intervals is a gap: not integrated
    )
    rest_threshold_A: float | None = (
        None  # a rest threshold given outright (the one BFL uses); else derived as above
    )

    def __post_init__(self):
        for option in fields(self):
            value = getattr(self, option.name)
            if value is None and option.name == "rest_threshold_A":
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{option.name} must be finite and non-negative")
        for count in ("dynamic_sign_changes", "dynamic_steps", "dynamic_min_run"):
            if getattr(self, count) < 1 or not isinstance(getattr(self, count), int):
                raise ValueError(f"{count} must be a positive integer")


@dataclass
class Segment:
    index: int
    first_row: int
    last_row: int
    start_s: float
    duration_s: float
    mode: str  # rest, charge, discharge, dynamic; unknown: no finite current in the segment
    control: str  # rest, CC, CV, CC-CV, varying, dynamic, unknown
    current_A: float | None  # signed set-point estimate: median |I| of the constant-current part
    charge_Ah: (
        float | None
    )  # signed integral of the current over the consecutive samples it can use
    energy_Wh: float | None
    v_start: float
    v_end: float
    v_min: float
    v_max: float
    records: tuple[int, int] | None = None
    step: int | None = None
    cycle: int | None = None
    label: str | None = None
    loop: int | None = None  # the tester's own loop counter
    step_end: str | None = None  # why the step ended, as BDS names the tester's reason
    end_current_A: float | None = None
    voltage_V: float | None = None  # held voltage of a CV part
    temperature_mean_C: float | None = None
    temperature_max_C: float | None = None
    sign_changes: int | None = None
    token: str | None = None
    members: dict = field(
        default_factory=dict, repr=False
    )  # pack members: {group: {member: (end, min, max)}}
    missing_current_rows: int | None = (
        None  # rows whose current is not a finite number (never read as zero)
    )
    uncovered_s: float | None = (
        None  # time inside the segment that was not integrated: gaps, missing values, resets
    )
    energy_uncovered_s: float | None = (
        None  # the same for the energy integral, when more is left out (missing voltage)
    )
    step_time_s: float | None = (
        None  # the source's own step clock at the segment's last sample (see step_clock_duration)
    )
    first_record_s: float | None = None  # recorded test time of the segment's first row
    last_record_s: float | None = None  # recorded test time of the segment's last row
    start_basis: str | None = (
        None  # 'step clock': start_s is the tester's step origin before the first row; else 'first record'
    )
    phases: list[Segment] | None = (
        None  # the parts of a numbered step whose current changes between rest, charge and discharge
    )
    median_current_A: float | None = None  # of such a part: the median |I| of its rows
    median_interval_s: float | None = None  # ... and the median time between its rows

    def timed(self, pulse_max_s: float) -> bool:
        """Carry the duration in a protocol token for rests and short CC steps."""
        return self.mode == "rest" or (
            self.mode in ("charge", "discharge")
            and self.control == "CC"
            and self.duration_s <= pulse_max_s
        )

    def as_json(self) -> dict:
        out = {"i": self.index, "rows": [self.first_row, self.last_row]}
        if self.records is not None:
            out["records"] = list(self.records)
        for key in ("step", "cycle", "label", "loop", "step_end"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        out.update(
            start_s=sig(self.start_s, digits=None),
            duration_s=sig(self.duration_s, digits=None),
            mode=self.mode,
            control=self.control,
            token=self.token,
            current_A=sig(self.current_A, digits=None),
        )
        for key in ("end_current_A", "voltage_V"):
            if getattr(self, key) is not None:
                out[key] = sig(getattr(self, key), digits=None)
        out.update(
            charge_Ah=sig(self.charge_Ah),
            energy_Wh=sig(self.energy_Wh),
            v_start=sig(self.v_start, digits=None),
            v_end=sig(self.v_end, digits=None),
            v_min=sig(self.v_min, digits=None),
            v_max=sig(self.v_max, digits=None),
        )
        if self.missing_current_rows:
            out["missing_current_rows"] = self.missing_current_rows
        if self.uncovered_s:
            out["uncovered_s"] = sig(self.uncovered_s)
        if self.energy_uncovered_s:
            out["energy_uncovered_s"] = sig(self.energy_uncovered_s)
        if self.step_time_s is not None:
            out["step_time_s"] = sig(self.step_time_s, digits=None)
        for key in ("first_record_s", "last_record_s", "start_basis"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        for key in ("temperature_mean_C", "temperature_max_C", "sign_changes"):
            if getattr(self, key) is not None:
                out[key] = sig(getattr(self, key)) if key != "sign_changes" else self.sign_changes
        for key in ("median_current_A", "median_interval_s"):
            if getattr(self, key) is not None:
                out[key] = sig(getattr(self, key), digits=None)
        if self.phases:
            out["phases"] = [part.as_json() for part in self.phases]
        return out


@dataclass
class Identification:
    segments: list[Segment]
    basis: dict
    scale_A: float
    rest_threshold_A: float
    sampling_s: float | None
    settings: IdentificationSettings


def sig(x, digits: int | None = 6):
    """Round to significant digits so that the JSON does not depend on floating-point noise."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return x if digits is None else float(f"{x:.{digits}g}")


def _column(frame, name: str, dtype=float):
    if name not in frame.columns:
        return None
    series = frame[name]
    if dtype is float:
        try:
            return series.cast(float, strict=False).to_numpy().astype(float)
        except Exception:  # noqa: BLE001
            return None
    # NumPy promotes nullable integers to floats, losing both None and large record IDs.
    if series.null_count():
        return np.asarray(series.to_list(), dtype=object)
    return series.to_numpy()


def _runs(keys: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) row ranges of equal consecutive keys."""
    n = len(keys)
    if n == 0:
        return []
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) if a.size else float("nan")


def cell_temperature_column(frame) -> str | None:
    found = [
        c for c in CELL_TEMPERATURES if c in frame.columns and frame[c].null_count() < frame.height
    ]
    if found:
        return found[0]
    others = [c for c in frame.columns if c.startswith("temperature_") and c.endswith("_deg_c")]
    return others[0] if others else None


def label_column(frame) -> str | None:
    return next(
        (c for c in LABEL_COLUMNS if c in frame.columns and frame[c].null_count() == 0), None
    )


_CADENCE_MIN_INTERVALS = 10


def _gap_limit(t: np.ndarray, sampling: float | None, s: IdentificationSettings) -> float | None:
    """Use the local cadence when supported. A faster step can also hide a gap
    if judged at the slower file cadence. Short steps retain the file estimate."""
    dt = np.diff(t)
    interval = sampling
    if np.count_nonzero(np.isfinite(dt) & (dt > 0)) >= _CADENCE_MIN_INTERVALS:
        interval = recorded_interval_median(t)
    return s.gap_factor * interval if interval else None


def _integral(y: np.ndarray, t: np.ndarray, limit: float | None) -> tuple[float | None, float]:
    """Trapezoid integral of y over t from consecutive pairs that are both finite and a forward step of at
    most ``limit`` seconds; and the time of the pairs left out (gaps, missing values, resets). Nothing is
    bridged or filled in. When time passed and no pair could be integrated the integral is unknown (None), not
    zero; one sample, or samples that share one time, are a covered zero."""
    if y.size < 2:
        return 0.0, 0.0
    d = np.diff(t)
    with np.errstate(invalid="ignore"):
        terms = d * (y[1:] + y[:-1]) / 2.0
        ok = np.isfinite(terms) & np.isfinite(d) & (d > 0)
        if limit is not None:
            ok &= d <= limit
        forward = np.isfinite(d) & (d > 0)
    left_out = float(np.add.reduce(np.where(forward & ~ok, d, 0.0)))
    if left_out and not ok.any():
        return None, left_out
    return float(np.add.reduce(np.where(ok, terms, 0.0))), left_out


def _cuts_by_current(
    current: np.ndarray, threshold: float, scale: float, s: IdentificationSettings
) -> list[tuple[int, int]]:
    finite = np.isfinite(current)
    level = np.where(finite, current, 0.0)
    # a run of missing values is its own run (unknown), never rest
    mode = np.where(~finite, 2, np.where(np.abs(level) <= threshold, 0, np.sign(level))).astype(int)
    cuts = set((np.flatnonzero(mode[1:] != mode[:-1]) + 1).tolist())
    jumps = (
        np.flatnonzero(
            (np.abs(np.diff(level)) > s.jump_fraction * scale)
            & (mode[1:] == mode[:-1])
            & (mode[1:] != 0)
            & (mode[1:] != 2)
        )
        + 1
    )
    cuts |= set(jumps.tolist())
    bounds = [0, *sorted(cuts), len(current)]
    runs = [(a, b) for a, b in itertools.pairwise(bounds) if b > a]
    # A single row between two runs, with a current between theirs, is a ramp sample: give it to the closer run.
    # One noisy row inside a run does not end it: what follows at the same level is the same run.
    merged: list[list[int]] = []
    median = absorbed = None  # of the last run: its current, and whether a single row was just given to it
    for a, b in runs:
        here = float(np.median(current[a:b])) if finite[a:b].all() else None
        near = here is not None and median is not None and abs(here - median) <= s.jump_fraction * scale
        if near and (b - a == 1 or (absorbed and mode[a] == mode[merged[-1][0]])):
            merged[-1][1] = b
            absorbed = b - a == 1
            continue
        merged.append([a, b])
        median, absorbed = here, False
    return [(a, b) for a, b in merged]


def current_scale(current: np.ndarray) -> float:
    a = np.abs(current[np.isfinite(current)])  # missing or non-finite current is missing, not zero
    scale = float(np.percentile(a, 99)) if a.size else 0.0
    return scale if scale > 0 else (float(a.max()) if a.size else 0.0)


def derived_rest_threshold(scale: float, settings: IdentificationSettings) -> float:
    return max(settings.rest_fraction * scale, settings.rest_floor_A)


def current_shape(
    current: np.ndarray, threshold: float, settings: IdentificationSettings | None = None
) -> tuple[str, int, int, int]:
    """Classify one segment's finite currents as ``rest``, ``dynamic`` or ``active``.

    Returns the class, the direction changes among the active samples and the counts of
    charge and discharge samples. This is the rule identify() applies to each segment,
    shared so that an analysis keeps a tester step whole whenever identify() calls it dynamic.
    """
    s = settings or IdentificationSettings()
    aa = np.abs(current)
    active = aa > threshold
    signs = np.sign(current[active])
    changes = int(np.count_nonzero(signs[1:] != signs[:-1])) if signs.size > 1 else 0
    pos, neg = int(np.count_nonzero(current > threshold)), int(np.count_nonzero(current < -threshold))
    steps_big = (
        int(np.count_nonzero(np.abs(np.diff(current)) > s.dynamic_step_fraction * aa.max()))
        if aa.size > 1
        else 0
    )
    if float(np.median(aa)) <= threshold and (pos + neg) <= 0.5 * current.size:
        return "rest", changes, pos, neg
    if (changes >= s.dynamic_sign_changes and min(pos, neg) >= 0.05 * (pos + neg)) or steps_big >= s.dynamic_steps:
        return "dynamic", changes, pos, neg
    return "active", changes, pos, neg


def _join_dynamic(
    runs: list[tuple[int, int]],
    current: np.ndarray,
    time: np.ndarray,
    threshold: float,
    s: IdentificationSettings,
) -> tuple[list[tuple[int, int]], int]:
    """Join long series of short segments (and short gaps between such series) into one block each.

    A block must be dynamic as a whole. Pulses with the rests between them are short too, but they are steps
    of their own. A series does not continue over a longer time without records.
    """

    def length(a, b):
        return float(time[b - 1] - time[a]) if b - a > 1 else 0.0

    def dynamic(first, last):
        rows = current[runs[first][0] : runs[last][1]]
        rows = rows[np.isfinite(rows)]
        return bool(rows.size) and current_shape(rows, threshold, s)[0] == "dynamic"

    def apart(i, j):  # from the last row of one run to the first row of another
        return float(time[runs[j][0]] - time[runs[i][1] - 1])

    short = [length(a, b) < s.dynamic_short_s for a, b in runs]
    blocks: list[list[int]] = []  # [first run, last run] of each dynamic block
    i = 0
    while i < len(runs):
        if short[i]:
            j = i
            while j + 1 < len(runs) and short[j + 1] and apart(j, j + 1) <= s.dynamic_bridge_s:
                j += 1
            if j - i + 1 >= s.dynamic_min_run and dynamic(i, j):
                if (
                    blocks
                    and apart(blocks[-1][1], i) <= s.dynamic_bridge_s
                    and dynamic(blocks[-1][0], j)
                ):
                    blocks[-1][1] = j
                else:
                    blocks.append([i, j])
            i = j + 1
        else:
            i += 1
    if not blocks:
        return runs, 0
    out: list[tuple[int, int]] = []
    i = 0
    for first, last in blocks:
        out += runs[i:first]
        out.append((runs[first][0], runs[last][1]))
        i = last + 1
    out += runs[i:]
    return out, len(blocks)


def current_phases(
    current: np.ndarray,
    time: np.ndarray,
    threshold: float,
    settings: IdentificationSettings | None = None,
) -> list[tuple[int, int, str]]:
    """Cut a recording without step numbers as identify() cuts it: [start, end) rows and their phase.

    Consecutive parts of one direction are one phase, whatever their levels. Shared, so that an analysis and the
    steps drafted from identify() count the same phases.
    """
    s = settings or IdentificationSettings()
    runs, _ = _join_dynamic(
        _cuts_by_current(current, threshold, current_scale(current), s), current, time, threshold, s
    )
    out: list[tuple[int, int, str]] = []
    for a, b in runs:
        known = current[a:b][np.isfinite(current[a:b])]
        phase = "unknown"
        if known.size:
            phase, _, pos, neg = current_shape(known, threshold, s)
            if phase == "active":
                phase = "charge" if pos >= neg else "discharge"
        if out and phase == out[-1][2] and phase in ("charge", "discharge"):
            out[-1] = (out[-1][0], b, phase)
        else:
            out.append((a, b, phase))
    return out


def source_phases(frame: pl.DataFrame) -> np.ndarray | None:
    """Rest, charge or discharge for every row as the tester labels them, or None where it does not say."""
    candidates = [name for name in ("step_type", "raw:Step Type") if name in frame.columns]
    if not candidates:
        return None
    values = frame[candidates[0]].cast(pl.String, strict=False).to_numpy()
    normalized: list[str | None] = []
    for value in values:
        text = "" if value is None else str(value).lower()
        if any(token in text for token in ("discharge", "dchg", "dischg")):
            normalized.append("discharge")
        elif any(token in text for token in ("charge", "chg", "cccv")):
            normalized.append("charge")
        elif any(token in text for token in ("rest", "pause", "ocv", "relax")):
            normalized.append("rest")
        else:
            normalized.append(None)
    if any(value is None for value in normalized):
        return None
    return np.asarray(normalized, dtype=object)


def _control(current: np.ndarray, voltage: np.ndarray, s: IdentificationSettings):
    """(control, set-point |I|, end |I| or None, held voltage or None) of a charge or discharge segment."""
    a = np.abs(current)
    n = a.size
    med = recorded_median(a)  # a recorded level, without binary noise from averaging two samples
    if n < 4 or med == 0:
        return "CC", med, None, None
    if (_pct(a, 95) - _pct(a, 5)) / med <= s.cc_spread:
        return "CC", med, None, None
    finite_v = voltage[np.isfinite(voltage)]
    if finite_v.size and _pct(finite_v, 95) - _pct(finite_v, 5) <= s.cv_spread_V:
        return "CV", float(a[-1]), float(a[-1]), recorded_median(finite_v)
    head = float(np.median(a[: max(3, n // 10)]))
    below = np.flatnonzero(a < 0.95 * head)
    if below.size and below[0] >= 3:
        k = int(below[0])
        cc, tail = a[:k], voltage[k:]
        tail = tail[np.isfinite(tail)]
        cc_med = recorded_median(cc)
        if (
            cc_med > 0
            and (_pct(cc, 95) - _pct(cc, 5)) / cc_med <= s.cc_spread
            and tail.size
            and _pct(tail, 95) - _pct(tail, 5) <= 2 * s.cv_spread_V
        ):
            return "CC-CV", cc_med, float(a[-1]), recorded_median(tail)
    return "varying", med, None, None


def identify(
    frame: pl.DataFrame,
    settings: IdentificationSettings | None = None,
    members: dict[str, dict[str, str]] | None = None,
) -> Identification:
    """Identify programme segments of a BDS frame, without fitting or writing files.

    Requires seconds, charge-positive amperes and volts. The caller verifies
    polarity and units at intake. Indexes refer to inclusive source frame rows.
    No nominal capacity, cycle index, declared test or filename is required.
    """
    s = settings or IdentificationSettings()
    time = _column(frame, "test_time_s")
    current = _column(frame, "current_a")
    voltage = _column(frame, "voltage_v")
    if time is None or current is None or voltage is None:
        raise ValueError("the frame needs test_time_s, current_a and voltage_v")
    edges, clocks = step_support(frame)
    n = len(time)
    if not n or not np.all(np.isfinite(time)) or np.any(np.diff(time) < 0):
        raise ValueError("identify requires finite, nondecreasing test_time_s in source order")
    scale = current_scale(current)
    threshold = (
        s.rest_threshold_A
        if s.rest_threshold_A is not None
        else derived_rest_threshold(scale, s)
    )
    # Float-backed counters can use NaN for an absent ID. Apply the same fallback
    # as for nulls before choosing the cut basis or recording source bounds.
    counters = [
        pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name)
        for name in ("step_index", "cycle_index", "record_index")
        if name in frame.columns and frame[name].dtype.is_float()
    ]
    if counters:
        frame = frame.with_columns(counters)
    steps = _column(frame, "step_index", dtype=object)
    cycles = _column(frame, "cycle_index", dtype=object)
    records = _column(frame, "record_index", dtype=object)
    loops, step_ends, step_labels = (
        _column(frame, name, dtype=object) for name in ("loop_index", "step_end", "step_label")
    )
    label_name = label_column(frame)
    labels = _column(frame, label_name, dtype=object) if label_name else None
    temp_name = cell_temperature_column(frame)
    temperature = _column(frame, temp_name) if temp_name else None

    joined = 0
    if steps is not None and 0 < frame["step_index"].null_count() < n:
        numbered = np.flatnonzero(~frame["step_index"].is_null().to_numpy())
        if (
            numbered[-1] - numbered[0] + 1 == numbered.size
        ):  # rows without a step only before or after the programme:
            frame = frame.with_columns(
                frame["step_index"].fill_null(-1)
            )  # numbered -1, as BFL numbers them
            steps = _column(frame, "step_index", dtype=object)
    if steps is not None and frame["step_index"].null_count() == 0:
        key = (
            steps
            if cycles is None or frame["cycle_index"].null_count()
            else np.array(
                [f"{c}/{p}" for c, p in zip(cycles.tolist(), steps.tolist(), strict=True)],
                dtype=object,
            )
        )
        runs = _runs(key)
        basis = {
            "method": "step column",
            "column": "step_index" + ("" if key is steps else " with cycle_index"),
        }
    elif labels is not None:
        runs = _runs(labels)
        basis = {"method": "step label", "column": label_name}
        if steps is not None:
            basis["note"] = (
                f"step_index has {frame['step_index'].null_count()} empty rows; not used"
            )
    else:
        runs = _cuts_by_current(current, threshold, scale, s)
        runs, joined = _join_dynamic(runs, current, time, threshold, s)
        basis = {"method": "current change points", "column": "current_a"}
        if steps is not None:
            basis["note"] = (
                f"step_index has {frame['step_index'].null_count()} empty rows; not used"
            )
    if joined:
        basis["dynamic_blocks_joined"] = joined

    sampling = recorded_interval_median(time)  # the median positive interval, as written in the export

    member_arrays = {
        group: {name: _column(frame, column) for name, column in mapping.items()}
        for group, mapping in (members or {}).items()
    }

    def measured(index: int, a0: int, b0: int, part: bool = False) -> Segment:
        rows = slice(a0, b0)
        I, V, t = current[rows], voltage[rows], time[rows]
        known = np.isfinite(I)
        Ik, Vk = I[known], V[known]  # the mode is read from the samples that have a current
        sign_changes = None
        if not Ik.size:
            mode, control, setpoint, end_i, held = "unknown", "unknown", None, None, None
        else:
            shape, changes, pos, neg = current_shape(Ik, threshold, s)
            if shape == "rest":
                mode, control, setpoint, end_i, held = "rest", "rest", 0.0, None, None
            elif shape == "dynamic":
                mode, control, setpoint, end_i, held = (
                    "dynamic",
                    "dynamic",
                    float(np.sqrt(np.mean(Ik**2))),
                    None,
                    None,
                )
                sign_changes = changes
            else:
                mode = "charge" if pos >= neg else "discharge"
                control, setpoint, end_i, held = _control(Ik, Vk, s)
                if (
                    control == "CC"
                    and step_ends is not None
                    and step_labels is not None
                    and step_ends[b0 - 1] == "current"
                    and "CC-CV" in str(step_labels[a0]).upper()
                ):  # a taper too short to show in the current's spread, stated by the tester
                    control, end_i, held = "CC-CV", float(abs(Ik[-1])), float(Vk[-1])
        sign = -1.0 if mode == "discharge" else 1.0
        duration = recorded_difference(edges[b0], edges[a0])
        if b0 == n and clocks.get(a0) is None and not part:  # an analysis ends a phase at the last record
            # Preserve the programme-token convention for recordings without a step clock.
            duration = recorded_difference(duration, -(sampling or 0.0))  # exact sum, as written
        limit = _gap_limit(t, sampling, s)
        charge, uncovered = _integral(I, t, limit)
        energy, energy_uncovered = _integral(I * V, t, limit)
        power_pairs = int(np.count_nonzero(np.isfinite(I * V))) if I.size else 0
        finite_v = V[np.isfinite(V)]
        seg = Segment(
            index=index,
            first_row=a0,
            last_row=b0 - 1,
            start_s=float(edges[a0]),
            duration_s=duration,
            mode=mode,
            control=control,
            current_A=None
            if setpoint is None
            else (sign * setpoint if mode != "dynamic" else setpoint),
            # no current and voltage measured together: the energy is unknown, not zero
            charge_Ah=charge / 3600.0 if Ik.size and charge is not None else None,
            energy_Wh=energy / 3600.0 if power_pairs >= 2 and energy is not None else None,
            missing_current_rows=int(I.size - Ik.size) or None,
            uncovered_s=uncovered or None,
            energy_uncovered_s=(
                energy_uncovered if power_pairs >= 2 and energy_uncovered > uncovered else None
            ),
            step_time_s=clocks.get(a0),
            first_record_s=float(time[a0]),
            last_record_s=float(time[b0 - 1]),
            start_basis="step clock" if edges[a0] != time[a0] else "first record",
            v_start=float(finite_v[0]) if finite_v.size else float("nan"),
            v_end=float(finite_v[-1]) if finite_v.size else float("nan"),
            v_min=float(finite_v.min()) if finite_v.size else float("nan"),
            v_max=float(finite_v.max()) if finite_v.size else float("nan"),
            end_current_A=sign * end_i if end_i is not None else None,
            voltage_V=held,
            sign_changes=sign_changes,
        )
        if records is not None:
            seg.records = (
                (int(records[a0]), int(records[b0 - 1]))
                if records[a0] is not None and records[b0 - 1] is not None
                else None
            )
        if steps is not None and basis["method"] == "step column":
            seg.step = int(steps[a0])
            if (
                cycles is not None
                and cycles[a0] is not None
                and not (isinstance(cycles[a0], float) and math.isnan(cycles[a0]))
            ):
                seg.cycle = int(cycles[a0])
            if loops is not None and loops[a0] is not None:
                seg.loop = int(loops[a0])
            if step_ends is not None:
                seg.step_end = step_ends[b0 - 1]
        if labels is not None:
            seg.label = str(labels[a0])
        if temperature is not None:
            tt = temperature[rows]
            tt = tt[np.isfinite(tt)]
            if tt.size:
                seg.temperature_mean_C, seg.temperature_max_C = float(tt.mean()), float(tt.max())
        for group, columns in member_arrays.items():
            values = {}
            for member, x in columns.items():
                if x is None:
                    continue
                x = x[rows]
                x = x[np.isfinite(x)]
                if x.size:
                    values[member] = (float(x[-1]), float(x.min()), float(x.max()))
            seg.members[group] = values
        return seg

    out = [measured(index, a0, b0) for index, (a0, b0) in enumerate(runs)]
    if basis["method"] == "step column" and source_phases(frame) is None:
        # An analysis also cuts a numbered step where its current changes between rest, charge and discharge.
        finite = np.isfinite(current)
        level = np.where(finite, current, 0.0)
        phase = np.where(~finite, 2, np.where(np.abs(level) <= threshold, 0, np.sign(level))).astype(int)
        cuts = np.flatnonzero(phase[1:] != phase[:-1]) + 1
        for seg in out:
            inside = cuts[np.searchsorted(cuts, seg.first_row, "right") : np.searchsorted(cuts, seg.last_row, "right")]
            if seg.mode == "dynamic" or not inside.size:
                continue
            seg.phases = []
            for a0, b0 in itertools.pairwise([seg.first_row, *inside.tolist(), seg.last_row + 1]):
                part = measured(seg.index, a0, b0, part=True)
                known = current[a0:b0][finite[a0:b0]]
                part.mode = {0: "rest", 1: "charge", -1: "discharge", 2: "unknown"}[int(phase[a0])]
                part.median_current_A = recorded_median(np.abs(known)) if known.size else None
                part.median_interval_s = recorded_interval_median(time[a0:b0])
                seg.phases.append(part)
    return Identification(out, basis, scale, threshold, sampling, s)

"""Infer procedure steps from measured segments. No file names or declared protocols."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
from statistics import median

PULSE_MAX_S = 60  # a time-ended constant-current step this short is proposed as a pulse


def _elapsed(seg: dict) -> float | None:
    """A step's elapsed time: the source's own step clock at its last sample where identify read one, else the
    span identify measured (which misses the time before the step's first sample was logged)."""
    return seg.get("step_time_s") if seg.get("step_time_s") is not None else seg.get("duration_s")


def _samples(seg: dict) -> int | None:
    rows = seg.get("rows")
    return rows[1] - rows[0] + 1 if rows else None


# A step the tester ended for one of these reasons did not run to a voltage or current limit.
STOPPED_SHORT = {"time", "capacity", "function", "aborted", "error"}
TRANSITION_MAX_S = 1.0  # a step of one or two samples lasting less than this is the instrument passing between steps
HANDOVER_FRACTION = 0.05  # ... at a current between its neighbours' currents, within this fraction of the larger


def _neighbours(
    segments: list[dict], numbered: bool = True
) -> dict[int, tuple[dict | None, dict | None]]:
    """Each segment's neighbours in the file, by identity. Without step numbers, the nearest that are not brief:
    the current can pass through several brief parts on its way from one step to the next."""
    steps = [numbered or not _brief(seg, numbered=False) for seg in segments]
    before, after = [], []
    last = None
    for seg, step in zip(segments, steps, strict=True):
        before.append(last)
        last = seg if step else last
    last = None
    for seg, step in zip(reversed(segments), reversed(steps), strict=True):
        after.append(last)
        last = seg if step else last
    return {id(seg): ends for seg, ends in zip(segments, zip(before, reversed(after), strict=True), strict=True)}


def _at(seg: dict | None, end: str) -> float | None:
    """A neighbour's current where it meets the brief step: a CV step's end current where it ends, else its
    current; a rest is zero; a dynamic or unknown segment gives none."""
    if seg is None or seg.get("mode") in ("dynamic", "unknown"):
        return None
    if end == "last" and seg.get("end_current_A") is not None:
        return seg["end_current_A"]
    if seg.get("current_A") is not None:
        return seg["current_A"]
    return 0.0 if seg.get("mode") == "rest" else None


def _handover(seg: dict, before: dict | None, after: dict | None, tolerance: float) -> bool:
    """Is a brief step's current part of the hand-over between its neighbours: between the current the step before
    ended at and the current of the step after (an Arbin sample at -3 mA before a C/5 discharge, the tail of a CV
    taper logged under a step of its own), within HANDOVER_FRACTION of the larger? A current outside that span
    (-200 A between two rests, Battery-Context #143) is a step of its own."""
    level = seg.get("current_A")
    ends = [c for c in (_at(before, "last"), _at(after, "first")) if c is not None]
    if level is None or not ends:
        return False  # insufficient evidence to fold this step into its neighbour
    largest = max(abs(c) for c in ends)
    if abs(level) <= HANDOVER_FRACTION * largest or not level:
        return True  # at or near zero beside its neighbours: the instrument between steps
    margin = max(tolerance, HANDOVER_FRACTION) * largest
    return min(ends) - margin <= level <= max(ends) + margin


def _brief(seg: dict, numbered: bool = True) -> bool:
    """One or two samples lasting under TRANSITION_MAX_S, and the next step begins within two such spans: a long
    rest logged once, at its start, is not brief. Without step numbers a part is cut from the current alone, so
    its samples do not count: an overshoot logged every millisecond has twenty."""
    if not numbered:
        limit = 2 * TRANSITION_MAX_S if (_samples(seg) or 3) <= 2 else TRANSITION_MAX_S
        return seg.get("duration_s") is not None and seg["duration_s"] < limit
    return (
        (_samples(seg) or 3) <= 2
        and (_elapsed(seg) or TRANSITION_MAX_S) < TRANSITION_MAX_S
        and (seg.get("duration_s") or 0) < 2 * TRANSITION_MAX_S
    )


def _transition(
    occurrences: list[dict], around: dict | None = None, tolerance: float = 0.02, numbered: bool = True
) -> bool:
    """A step of one or two samples lasting under TRANSITION_MAX_S in every occurrence, by the source's step clock
    where identify read one (an Arbin step of one sample at 0.12 s into it), else by the span to the next step's
    first sample: the instrument passing between steps, not a rest or a current step (BFL may still measure a few
    milliamperes in it, and would call a rest a discharge). With the file's segments (``around``, from _neighbours)
    the step's current must also belong to the hand-over (_handover): duration and sample count alone do not
    tell a hand-over from a short step that reached a current of its own."""
    return all(
        _brief(o, numbered)
        and (around is None or _handover(o, *around.get(id(o), (None, None)), tolerance))
        for o in occurrences
    )


def _how_it_ends(occurrences: list[dict]) -> tuple[str, float] | None:
    """Describe a pattern in the recorded endings. Only the programme establishes a limit.

    For differing end voltages, report the common whole-second duration (at least
    three quarters of repeats) or a common transferred charge (within 0.5%).
    """
    if len(occurrences) < 2:
        return None
    ends = [o["v_end"] for o in occurrences if o.get("v_end") is not None]
    if not ends or max(ends) - min(ends) <= 0.02:
        return None
    clocks = [o.get("step_time_s") for o in occurrences]
    if all(c is not None for c in clocks):
        whole = Counter(round(c) for c in clocks if abs(c - round(c)) <= 0.01 and round(c) > 0)
        if whole:
            seconds, count = whole.most_common(1)[0]
            if count >= 0.75 * len(occurrences) and max(clocks) <= seconds + 0.01:
                return "time", float(seconds)
    charges = [abs(o["charge_Ah"]) for o in occurrences if o.get("charge_Ah") is not None]
    if len(charges) == len(occurrences):
        middle = sorted(charges)[len(charges) // 2]
        if middle > 0 and max(abs(q - middle) for q in charges) <= 0.005 * middle:
            return "charge", float(f"{middle:.4g}")
    return None


def _phases(segments: list[dict]) -> list[dict]:
    """A file without a step column: consecutive segments of the same direction joined into one, as BFL cuts such
    a file (by direction alone). A constant-current part followed by a constant-voltage part is one CC-CV segment.
    A brief part at either end is the current rising or falling: the phase keeps the numbers of its main part.
    Other joins keep the first part's numbers and are marked as joined, for a person to describe."""
    out: list[dict] = []
    for seg in segments:
        last = out[-1] if out else None
        if (
            last is not None
            and seg.get("mode") == last.get("mode")
            and seg.get("mode") in ("charge", "discharge")
        ):
            ramp = _brief(last, numbered=False), _brief(seg, numbered=False)
            joined = dict(last)
            if ramp == (True, False):
                joined = {**seg, **{k: last[k] for k in ("start_s", "v_start", "first_record_s", "start_basis") if k in last}}
            elif ramp == (False, True):
                pass
            elif last.get("control") == "CC" and seg.get("control") == "CV":
                joined.update(
                    control="CC-CV",
                    voltage_V=seg.get("voltage_V") or seg.get("v_end"),
                    end_current_A=seg.get("end_current_A"),
                )
            else:
                joined.update(control="joined")
            joined.update(
                v_end=seg.get("v_end"),
                duration_s=(last.get("duration_s") or 0) + (seg.get("duration_s") or 0),
            )
            for bounds in ("rows", "records"):
                if last.get(bounds) and seg.get(bounds):
                    joined[bounds] = [last[bounds][0], seg[bounds][1]]
            out[-1] = joined
        else:
            out.append(seg)
    return out


@dataclass(frozen=True)
class ProgrammeStep:
    """All occurrences inform one candidate. The representative retains measured values."""

    number: int
    segment: dict
    kind: str
    occurrences: int
    samples: int | None
    elapsed_s: float | None
    ending: tuple[str, float] | None
    initial_discharge: bool
    transition_limit_s: float = TRANSITION_MAX_S
    # Within a file, ordinal 1 is the first contiguous run of this step number.
    ordinals: tuple[int, ...] = ()
    variants: tuple[ProgrammeStep, ...] = ()
    soc_adjustment: bool = False


def _pulse_context(
    segments: list[dict], repeats: dict, around: dict | None = None
) -> tuple[dict, set[tuple[int, int]]]:
    """Look for rest-bounded pulses and the longer discharge after opposite pulse pairs."""
    timers = {}
    for number, group in repeats.items():
        if len(group) < 2:
            continue
        durations = [_elapsed(s) for s in group]
        ending = _how_it_ends(group)
        if ending and ending[0] == "time" and ending[1] <= PULSE_MAX_S:
            timers[number] = [ending] * len(group)  # includes early cuts
        elif all(durations):
            # Retain different repeated timer settings even at the same current.
            typical = median(durations)
            if 0 < typical <= PULSE_MAX_S and all(
                abs(t - typical) <= 0.02 * typical for t in durations
            ):
                timers[number] = [("time", typical)] * len(group)
            else:
                seconds = [round(t) if abs(t - round(t)) <= 0.01 else None for t in durations]
                counts = Counter(seconds)
                timers[number] = [
                    ("time", t) if t and 0 < t <= PULSE_MAX_S and counts[t] >= 2 else None
                    for t in seconds
                ]
    pulses, changes, clocked = {}, set(), set()
    counts = Counter()
    directions = set()
    previous = []
    for i, seg in enumerate(segments):
        mode, number = seg.get("mode"), seg.get("step")
        counts[number] += 1
        key = number, counts[number]
        if mode == "rest" or _transition([seg], around):
            continue
        timer = timers[number][counts[number] - 1] if number in timers else None
        if (
            mode in ("charge", "discharge")
            and timer
            and 0 < i < len(segments) - 1
            and segments[i - 1].get("mode") == segments[i + 1].get("mode") == "rest"
            and (_samples(seg) or 0) >= 3
        ):
            pulses[key] = timer
            directions.add(mode)
            if seg.get("step_time_s") is not None:
                clocked.add(key)
            previous = [*previous[-1:], seg]
            continue
        if (
            len(previous) == 2
            and previous[0]["mode"] != previous[1]["mode"]
            and mode == "discharge"
            and seg.get("control") == "CC"
            and len(repeats.get(number, [])) > 1
            and (_elapsed(seg) or 0) > max(_elapsed(s) or 0 for s in previous)
        ):
            ends = [s["v_end"] for s in repeats[number] if s.get("v_end") is not None]
            if ends and max(ends) - min(ends) > 0.02:
                changes.add(key)
        previous = []
    # Without a timer, repeated unipolar loads in separate cycles are ambiguous.
    # Only use sample-span timing for paired pulses. The full detector is independent.
    if len(directions) < 2:
        pulses = {key: pulses[key] for key in clocked}
    return pulses, changes


def _groups(found, pulses, changes, before_charge, stopped, tolerance):
    """Partition repeats by operation and level, keeping original ordinals for the draft."""
    groups = {}
    for ordinal, seg in enumerate(found, 1):
        occurrence = seg.get("step"), ordinal
        key = (
            seg.get("mode"),
            seg.get("control"),
            pulses.get(occurrence),
            occurrence in changes,
            occurrence in before_charge and occurrence not in pulses,
            occurrence in stopped and occurrence not in pulses,
        )
        groups.setdefault(key, []).append((ordinal, seg))
    for (mode, control, pulse, adjustment, initial, short), rows in groups.items():

        def level(row, control=control, mode=mode):
            segment = row[1]
            if mode == "rest":
                return round(_elapsed(segment) or 0)
            if control == "CV":
                return segment.get("voltage_V") or segment.get("v_end") or 0
            return abs(segment.get("current_A") or 0) if mode in ("charge", "discharge") else 0

        group = []
        for row in sorted(rows, key=level):
            if group and level(row) - level(group[0]) > (
                0.01 if control == "CV" else tolerance * level(group[0])
            ):
                yield group, pulse, adjustment, initial, short
                group = []
            group.append(row)
        yield group, pulse, adjustment, initial, short


def identify_steps(
    segments: list[dict], *, current_tolerance_rel: float = 0.02
) -> list[ProgrammeStep]:
    """Group serialized segments by tester step; infer the termination from all repeats.

    Step -1 is outside the numbered programme. Without step numbers, consecutive
    like-direction parts form one phase, including a split CC then CV charge.
    A timed pulse proposal alone never establishes a full HPPC test.
    Where the tester says why steps ended, a discharge that was stopped short, or that follows a charge
    stopped short, is a partial discharge: it does not run from full to empty.
    """
    steps = []
    numbered = any(seg.get("step") is not None for seg in segments)
    if not numbered:
        segments = _phases(segments)
    around = _neighbours(segments, numbered)

    def passing(found):
        return _transition(found, around, current_tolerance_rel, numbered)

    occurrences: OrderedDict[int, list[dict]] = OrderedDict()
    charged = False
    before_charge, stopped = set(), set()
    charge_end = None
    for order, seg in enumerate(segments, start=1):
        number = (
            int(seg["step"])
            if numbered and seg.get("step") is not None
            else (None if numbered else order)
        )
        if number == -1:
            continue
        if number is not None:
            occurrences.setdefault(number, []).append(seg)
            if not charged and seg.get("mode") == "discharge":
                before_charge.add((number, len(occurrences[number])))
            if seg.get("mode") == "discharge" and STOPPED_SHORT & {charge_end, seg.get("step_end")}:
                stopped.add((number, len(occurrences[number])))
            if seg.get("mode") == "charge" and not passing([seg]):
                charged = True
                charge_end = seg.get("step_end")
    pulses, changes = _pulse_context(segments, occurrences, around)
    for number, found in occurrences.items():
        transition = found[-1] is not segments[-1] and passing(found)
        variants = []
        for group, pulse, adjustment, uncharged, short in _groups(
            found, pulses, changes, before_charge, stopped, current_tolerance_rel
        ):
            # Pick a measured representative near the middle of the level.
            seg = group[len(group) // 2][1]
            mode, control = seg.get("mode"), seg.get("control")
            ending = pulse or (_how_it_ends([s for _, s in group]) if control == "CC" else None)
            initial = False
            if transition:
                kind = "transition"
            elif mode == "rest":
                kind = "rest"
            elif pulse:
                kind = f"pulse_{mode}"
            elif control == "CC-CV" and mode == "charge":
                kind = "cccv_charge"
            elif control == "CV" and mode == "charge":
                kind = "cv_charge"
            elif control == "CC-CV" and mode == "discharge" and (uncharged or short):
                kind, initial = "partial_discharge", uncharged
            elif control == "CC" and mode in ("charge", "discharge"):
                if adjustment:
                    kind = "partial_discharge"
                elif ending and ending[0] == "time" and ending[1] <= PULSE_MAX_S:
                    kind = f"pulse_{mode}"
                elif ending and mode == "discharge":
                    kind = "partial_discharge"
                elif uncharged:
                    kind, initial = "partial_discharge", True
                elif short:
                    kind = "partial_discharge"
                else:
                    kind = f"cc_{mode}"
            else:
                kind = "other"
            ordinals = tuple(sorted(i for i, _ in group))
            variants.append(
                ProgrammeStep(
                    number,
                    seg,
                    kind,
                    len(group),
                    _samples(seg),
                    _elapsed(seg),
                    ending,
                    initial,
                    ordinals=ordinals,
                    soc_adjustment=adjustment,
                )
            )
        variants.sort(key=lambda v: v.ordinals[0])
        if len(variants) == 1:
            steps.append(variants[0])
        else:
            # A consumer that cannot represent variants must never receive a single setpoint.
            kinds = {v.kind for v in variants}
            kind = variants[0].kind if len(kinds) == 1 else "other"
            steps.append(
                ProgrammeStep(
                    number, {}, kind, len(found), None, None, None, False, variants=tuple(variants)
                )
            )
    return steps

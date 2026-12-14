"""Infer procedure steps from measured segments. No file names or declared protocols."""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass

PULSE_MAX_S = 60  # a time-ended constant-current step this short is proposed as a pulse


def _elapsed(seg: dict) -> float | None:
    """A step's elapsed time: the source's own step clock at its last sample where identify read one, else the
    span identify measured (which misses the time before the step's first sample was logged)."""
    return seg.get("step_time_s") if seg.get("step_time_s") is not None else seg.get("duration_s")


def _samples(seg: dict) -> int | None:
    rows = seg.get("rows")
    return rows[1] - rows[0] + 1 if rows else None


TRANSITION_MAX_S = 1.0  # a step of one or two samples lasting less than this is the instrument passing between steps


def _transition(occurrences: list[dict]) -> bool:
    """A step of one or two samples lasting under TRANSITION_MAX_S in every occurrence, by the source's step clock
    where identify read one (an Arbin step of one sample at 0.12 s into it), else by the span to the next step's
    first sample: the instrument passing between steps, not a rest or a current step (BFL may still measure a few
    milliamperes in it, and would call a rest a discharge)."""
    # and the next step begins within two such spans: a long rest logged once, at its start, is not a transition
    return all(
        (_samples(o) or 3) <= 2
        and (_elapsed(o) or TRANSITION_MAX_S) < TRANSITION_MAX_S
        and (o.get("duration_s") or 0) < 2 * TRANSITION_MAX_S
        for o in occurrences
    )


def _how_it_ends(occurrences: list[dict]) -> tuple[str, float] | None:
    """How a repeated constant-current step ends, from all its occurrences, when its end voltages differ (a step that
    ends on a voltage ends at the same one each time): ("time", seconds) when at least three quarters of the
    occurrences ran the same whole number of seconds by the source's step clock (the rest ended early on another
    limit); ("charge", Ah) when every occurrence moved the same charge to 0.5 %; else None."""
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
            if count >= 0.75 * len(occurrences):
                return "time", float(seconds)
    charges = [abs(o["charge_Ah"]) for o in occurrences if o.get("charge_Ah") is not None]
    if len(charges) == len(occurrences):
        middle = sorted(charges)[len(charges) // 2]
        if middle > 0 and max(abs(q - middle) for q in charges) <= 0.005 * middle:
            return "charge", float(f"{middle:.4g}")
    return None


def _phases(segments: list[dict]) -> list[dict]:
    """A file without a step column: consecutive segments of the same direction joined into one, as BFL cuts such
    a file (by direction alone). A constant-current part followed by a constant-voltage part is one CC-CV segment;
    other joins keep the first part's numbers and are marked as joined, for a person to describe."""
    out: list[dict] = []
    for seg in segments:
        last = out[-1] if out else None
        if (
            last is not None
            and seg.get("mode") == last.get("mode")
            and seg.get("mode") in ("charge", "discharge")
        ):
            joined = dict(last)
            if last.get("control") == "CC" and seg.get("control") == "CV":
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


def identify_steps(segments: list[dict]) -> list[ProgrammeStep]:
    """Group serialized segments by tester step; infer the termination from all repeats.

    Step -1 is outside the numbered programme. Without step numbers, consecutive
    like-direction parts form one phase, including a split CC then CV charge.
    A timed pulse proposal alone never establishes a full HPPC test.
    """
    charged = False
    steps = []
    numbered = any(seg.get("step") is not None for seg in segments)
    if not numbered:
        segments = _phases(segments)
    occurrences: OrderedDict[int, list[dict]] = OrderedDict()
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
    final = segments[-1] if segments else None
    for number, found in occurrences.items():
        seg = found[0]
        mode, control = seg.get("mode"), seg.get("control")
        ending = None
        initial = False
        if found[-1] is not final and _transition(found):
            kind = "transition"
        elif mode == "rest":
            kind = "rest"
        elif control == "CC-CV" and mode == "charge":
            kind = "cccv_charge"
        elif control == "CV" and mode == "charge":
            kind = "cv_charge"
        elif control == "CC" and mode in ("charge", "discharge"):
            ending = _how_it_ends(found)
            if ending and ending[0] == "time" and ending[1] <= PULSE_MAX_S:
                kind = f"pulse_{mode}"
            elif ending and mode == "discharge":
                kind = "partial_discharge"
            elif mode == "discharge" and not charged:
                kind, initial = "partial_discharge", True
            else:
                kind = f"cc_{mode}"
        else:
            kind = "other"
        charged |= kind in ("cc_charge", "cv_charge", "cccv_charge")
        steps.append(
            ProgrammeStep(
                number, seg, kind, len(found), _samples(seg), _elapsed(seg), ending, initial
            )
        )
    return steps

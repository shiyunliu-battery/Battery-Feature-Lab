# Test structure, state of charge and pulse DC resistance

BFL looks at the current and voltage of a file and says what kind of test it holds, on what state-of-charge basis,
and, for every pulse, its DC resistance 0.1 s after the step began. It does so without a declared protocol and
without a fixed pulse length. What it cannot establish it says, with the reason.

BFL fits no equivalent circuit (no `R0`, `R1`, `C1`, `R2`, `C2` or time constant) and builds no open-circuit-voltage
curve against state of charge. Those belong to tools that take the time series from the package and say how they fit.

Every threshold below is a first-choice default in `DEFAULT_ANALYSIS_POLICY` (`analysis_policy` overrides it) and
awaits domain review. Nothing here is calibrated against a reference.

## Time at a step change

A numbered step starts again when the tester advances its cycle counter, even if the
step number and current direction stay the same. This preserves repeated drive profiles
within one recording. Files without a step column keep their phase boundaries.

For numbered steps the origin is the first test time minus the first step time, bounded by the
previous reading. A finite, nonnegative step clock must advance monotonically and its origin
must stay consistent within 20 ms. A phase change inside one step never restarts this clock.
Missing or inconsistent clocks retain the sample boundary. A long or unverifiable fallback
hold carries `unverified_boundary_hold`. The pulse search keeps its existing cap on such active
tails when the clock is unavailable.

Each phase interval retains the inclusive record bounds, first and last sample times, and
`support_start_time_s` through the exclusive `end_time_s`. The timing fields show the sample span,
tester elapsed time and unobserved head and tail separately. The sample trapezoid uses neither
extension. The step-clock ZOH estimates the head with the first sample and stops at the last
reading. The full ZOH also holds the final value to the next origin for contiguous file totals.
A one-sample estimate cannot establish a sample trapezoid.

Within a verified step, directional throughput and energy use trapezoids between
same-direction active samples. This reduces the bias from holding a high current
throughout a sparsely logged taper. Rest transitions, reversals and missing or rejected
step clocks keep the previous hold. The first sample estimates the unlogged head.
The last sample estimates the handover for window totals. `step_clock_trapezoid_capacity`
stops at the final reading and `supported_trapezoid_capacity` includes the handover.
The corresponding energy fields use the same bounds. The measured counter change
within the segment is separate from `reported_capacity_since_previous`, which requires
a nondecreasing directional counter and records the preceding baseline. The latter
may include a handover. Neither estimate recovers the unobserved waveform.

For a charge or discharge with an unlogged start, use the preceding counter baseline only
when it lies at the verified origin or the preceding current was zero and is held at zero
until the origin. This comparison ends at the last sample of the phase, even if the numbered
step continues. Timing records the baseline, handover and comparison span (`since_previous`).
Otherwise compare the trapezoid and counter between paired logged readings (`logged`).
`integral_differs_from_tester_counter` marks a difference above 5 % of the counter and 1 mAh,
for example a short burst between readings logged every 60 s, or a counter that did not follow
this direction. Directional summaries add the counter totals, restarting where a step or cycle
resets the counter. A counter that decreases inside a step gives no total.

## Dynamic steps

After excluding rests, a numbered step stays one `dynamic` phase when the active current changes
direction at least ten times with at least 5 % of active samples in each direction, or jumps
by more than 5 % of its peak magnitude at least twenty times. The shape rule is shared with
`identify()`. The larger of the analysis and derived rest thresholds suppresses noise around zero. A dynamic
phase's integrals are throughputs in both directions. Capacity curves, pulses and profiles
use charge and discharge phases only.

## What a pulse test is

A step is a pulse candidate when it is a constant-current step (plateau coefficient of variation at most 0.05),
preceded and followed by a rest (the rest before it at least `max(1 s, 2 dt)`), with no gap in its samples, at least
3 samples, and moves at most 5 % of the reference capacity. A step may open with samples whose current is still
rising to its plateau, as on a cycler whose current, or its reading of it, settles over the first seconds of a step:
the step is then judged on the plateau after the rise, the rise may last at most half the step
(`current_reaches_plateau_too_late` otherwise), and a sample is on the plateau within 5 % of the plateau current. A
current that falls towards the end of the step (a constant-voltage taper) is not a rise. A file holds a pulse test only when at least 3
candidates share a duration (within 10 % or 1.5 sampling intervals; direction is ignored). So 2 s, 5 s, 20 s and 45 s
pulses are all pulse tests when they repeat, and one stray step of any length is not. Voltage-limited steps are not pulses. A step with unknown termination remains a candidate away from a
stated voltage limit and is flagged (`pulse_termination_unverified`). Steps that fail say why in
`operation.rejected_steps` (`current_not_constant`, `fewer_than_3_steps_of_equal_duration`,
`moves_more_charge_than_a_pulse`, `not_followed_by_rest`, and so on).

Pulses are grouped into blocks; a block ends where more than 30 % of the capacity moves between two pulses
(cycling between two reference tests). Each block (`operation.pulse_block`) records its pulse count, durations,
currents, rests, state-of-charge levels (5 % bins), how many pulses rose to their plateau and the longest rise
(`pulses_with_current_rise`, `longest_current_rise_s`), and where it sits: cycle index, cumulative throughput and
equivalent full cycles at its start. A pulse that rises to its plateau has no 0.1 s DC resistance unless its current
at 0.1 s is already on the plateau (`dcir_bracket_not_on_current_plateau`).

GITT (`operation.gitt`) is a run of at least 5 regular steps of equal duration that each start from rest, have at
least 3 samples, move 0.5–25 % of the capacity, and are each followed by a rest at least half as long. GITT candidates are evaluated first. Where the
step also fits the pulse charge fraction, the rest must be at least twice as long and the current at most 1C. The steps follow each other: no charge or discharge of more than a few samples lies between two of them.
Steps of the same size that are separated by charging or discharging (a pulse repeated in every cycle, or the
one-sample step a cycler logs when a discharge reaches its cutoff) are not a titration. A rest that the cycler
splits into several programme steps (repeated until the voltage settles) is one rest. A low-rate run
(`operation.low_rate_run`) holds at least 80 % of the capacity the file shows at C/20 or less, with 5 % for a recorded
rate that differs from the programmed one (`low_rate_max_c_rate` 0.0525). The rate is taken from
the rated capacity (`nominal_capacity_ah`), so a test keeps its rate while the cell ages, and from the capacity the
file shows only when no rated capacity is given (`c_rate_basis` says which).

Each titration has its own table (`response.gitt_ocv`): one row for the rest before step 1 (`after_step` 0) and one
for the rest after each step, with the last voltage sample of the rest, the charge moved since step 1 began, the
state of charge where the file has a basis, the rest duration and the voltage slope over the last
`relaxation_end_window_s` of the rest (not given when the samples there span less than half the window). The last
sample is the steady-state voltage of Weppner and Huggins (1977); PyProBE (`pulsing.get_ocv_curve`) and cellpy
(`examples/05_GITT.ipynb`) take the same sample, and on the DLR BAK CG50 anode titration it reproduces the
authors' published OCV table at 119 of 120 points (the other differs by one voltage step, 0.19 mV). A
zero-current record that the cycler logs under a step's own programme line belongs to the step, not the rest.
Charge and discharge titrations are never mixed, and the table is not turned into a curve: no point is interpolated,
averaged with the other direction or chosen as an open-circuit-voltage source. No diffusion coefficient is given: it
needs electrode geometry that the time series does not hold.

## State of charge

The basis is measured, not assumed. A *large* charge (at least half the nominal capacity, or half the largest run
when none is given) that ends at the cell's upper cutoff voltage sets 100 %; a large discharge that ends at its lower
cutoff sets 0 %. A 10 s charge pulse that touches the upper voltage at high state of charge is not a full charge.
Between anchors the state of charge follows the cumulative charge. Capacities are the net charge between the
*nearest* anchors of opposite states (the last of one state, the first of the next), charge and discharge
separately: where a cell is fully charged, partly used and fully charged again, only the charge from the empty cell
to the first full charge measures the capacity, and the use in between is counted with the measured capacity until the
next anchor resets the state. The reference capacity is the median measured discharge capacity (else charge, else the
nominal capacity, else the largest swing of the net charge in the file, which a titration alone also sets).

The current of the last sample of a charge or discharge run is held for the usual sample interval of that run, not
across the gap to the next sample. Rests are often logged more slowly than steps (60 s against 10 s), and holding a 1.5 A
step current across such a gap adds 25 mAh to every step (0.5 Ah over a 19-level ladder).

`operation.soc_basis` carries the quality flags `charge_and_discharge_capacity_differ` and
`capacity_differs_between_repeats` when the measured capacities differ by more than 5 % (`capacity_agreement_fraction`);
the capacity and the state of charge built on it are then a doubtful basis, and the record says so.

Explicitly declared voltage limits define the SOC window. Repeated run endpoints can define an observed window
only, even when the endpoint measurements agree. The SOC, GITT and pulse resistance records carry that scale, and the
pulse resistance records carry the SOC basis warnings. EFC is emitted only with a declared window and a consistent measured
discharge capacity.

## Pulse DC resistance at 0.1 s

Every accepted pulse, charge or discharge, has its own `response.pulse_dc_resistance` record with one metric,
`r_dc_0_1s`, the voltage change over the current change 0.1 s after the step began. It follows Naylor Marlow, Chen
and Wu (2024), [Degradation in parallel-connected lithium-ion battery packs under thermal
gradients](https://doi.org/10.1038/s44172-023-00153-5), and their
[`Calculate_HPPC_Resistance_Corr.m`](https://doi.org/10.5281/zenodo.10207731):

- The rest baseline is the mean of the rest samples in the last 2 s before the step began. A rest with no sample there
  (sparse logging) gives its last sample, and the record flags `rest_baseline_last_sample_only`. The script averages
  the last 11 rest samples (`rest.V(end-10:end)`), which span about 1-2 s at the 0.1-0.2 s rest logging of its own
  data (`1S2P_Deg_1106_HPPC_000_Cyc`); BFL keeps that time, not the count, which would mean 90 s at 10 s logging.
- Voltage and current are linearly interpolated at 0.1 s between the two samples that bracket it (an exact sample is
  used directly), then the voltage change is divided by the current change. The two samples must be on the current
  plateau (within `dcir_plateau_tolerance`, 5 %) and at most 0.2 s apart.
- The step clock must agree with elapsed test time, or the rest and the pulse must share the timestamp at the edge.
- Where these do not hold the metric is `not_computable` with the reason, and no other time stands in for 0.1 s:
  `dcir_time_not_bracketed` (the first sample of the pulse comes after 0.1 s, as on an Arbin tester that logs it at
  0.1002 s), `dcir_bracket_wider_than_0_2_s`, `dcir_bracket_not_on_current_plateau`, `pulse_step_clock_unverified`,
  `dcir_baseline_not_at_rest` and so on.

The record gives the pulse's block, place in the block, direction, current, duration, termination, the rest before
it, the state of charge at its start, and the checkpoint: the clock, the bracketing samples, the baseline samples, its
rule and its gap to the step. The value holds every process faster than 0.1 s and the start of the slower ones; it is
the apparent resistance of the pulse as measured, not the ohmic resistance of a circuit. A pulse that follows a short
rest after another pulse (the charge pulse of an HPPC pair) starts while the cell is still relaxing; `rest_before_s`
gives that rest. The per-file `response.pulse_dc_resistance_summary` counts the pulses by direction, those with a
value, and the reasons for the others.

## Using it

```bash
bfl analyze cell.parquet --output-dir out --nominal-capacity-ah 5 --voltage-limits-v 3.0 4.2
```

No extra is needed. The `--ecm-fit` and `--ocv-source` options, the `ecm` extra (PyBOP) and the `ecm_*` policy keys
were removed in 0.13.0.

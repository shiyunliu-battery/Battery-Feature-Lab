# Test structure, state of charge and equivalent-circuit fits

BFL looks at the current and voltage of a file and says what kind of test it holds, on what state-of-charge basis,
and, for pulses, what first- and second-order equivalent circuits the data support. It does so without a
declared protocol and without a fixed pulse length. What it cannot establish it says, with the reason.

Every threshold below is a first-choice default in `DEFAULT_ANALYSIS_POLICY` (`analysis_policy` overrides it) and
awaits domain review. Nothing here is calibrated against a reference.

## What a pulse test is

A step is a pulse candidate when it is a constant-current step (plateau coefficient of variation at most 0.05),
preceded and followed by a rest (the rest before it at least `max(1 s, 2 dt)`), with no gap in its samples, at least
3 samples, and moves at most 5 % of the reference capacity. A file holds a pulse test only when at least 3
candidates share a duration (within 10 % or 1.5 sampling intervals; direction is ignored). So 2 s, 5 s, 20 s and 45 s
pulses are all pulse tests when they repeat, and one stray step of any length is not. Voltage-limited steps are excluded from fitting. A step with unknown termination remains a candidate away from a
stated voltage limit and is flagged in the fit. Steps that fail say why in
`operation.rejected_steps` (`current_not_constant`, `fewer_than_3_steps_of_equal_duration`,
`moves_more_charge_than_a_pulse`, `not_followed_by_rest`, and so on).

Pulses are grouped into blocks; a block ends where more than 30 % of the capacity moves between two pulses
(cycling between two reference tests). Each block (`operation.pulse_block`) records its pulse count, durations,
currents, rests, state-of-charge levels (5 % bins), and where it sits: cycle index, cumulative throughput and
equivalent full cycles at its start.

GITT (`operation.gitt`) is a run of at least 5 regular steps of equal duration that each start from rest, have at
least 3 samples, move 0.5–25 % of the capacity, and are each followed by a rest at least half as long. GITT candidates are evaluated first. Where the
step also fits the pulse charge fraction, the rest must be at least twice as long and the current at most 1C. The steps follow each other: no charge or discharge of more than a few samples lies between two of them.
Steps of the same size that are separated by charging or discharging (a pulse repeated in every cycle, or the
one-sample step a cycler logs when a discharge reaches its cutoff) are not a titration. A rest that the cycler
splits into several programme steps (repeated until the voltage settles) is one rest. A low-rate run
(`operation.low_rate_run`) holds at least 80 % of the capacity at C/10 or less.

Each titration has its own table (`response.gitt_ocv`): one row for the rest before step 1 (`after_step` 0) and one
for the rest after each step, with the last voltage sample of the rest, the charge moved since step 1 began, the
state of charge where the file has a basis, the rest duration and the voltage slope over the last
`relaxation_end_window_s` of the rest (not given when the samples there span less than half the window). The last
sample is the steady-state voltage of Weppner and Huggins (1977); PyProBE (`pulsing.get_ocv_curve`) and cellpy
(`examples/05_GITT.ipynb`) take the same sample, and on the DLR BAK CG50 anode titration it reproduces the
authors' published OCV table at 119 of 120 points (the other differs by one voltage step, 0.19 mV). A
zero-current record that the cycler logs under a step's own programme line belongs to the step, not the rest.
Charge and discharge titrations are never mixed. No diffusion coefficient is given: it needs electrode geometry
that the time series does not hold.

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
only, even when the endpoint measurements agree. The SOC, OCV and ECM records carry that scale, and the ECM
records carry the SOC basis warnings. EFC is emitted only with a declared window and a consistent measured
discharge capacity.

## Open-circuit voltage

Sources are kept apart, and so are the charge and discharge branches of each: nothing is averaged and nothing is
interpolated. Every point is a measured value:

- `gitt`: the last sample of each rest of a titration (a titration of 10 steps gives its 11 rest ends, no more);
  the first titration of each direction is that branch.
- `low_rate`: recorded samples of the first low-rate run of each direction, the run's first and last sample and the
  first sample past each 1 % of SOC (a selection of samples, not a resampled curve).
- `pulse_rest`: the last sample of the rests before the pulses, one per 1 % of SOC; its branch is not stated.

Each branch is its own `response.ocv_source` record (`response.ocv_source:gitt:charge`, ...), with `interpolated:
false`. The first source present of that order is used for the slope and the fits (`--ocv-source` overrides it), and
a pulse takes the branch of its own direction, or a branch that is not stated; a charge pulse never takes a discharge
branch, so where only the other branch exists it gets no slope.

## Equivalent circuit parameters

Only the parameters of a first- and a second-order Thevenin circuit are produced (`response.ecm_fit`,
`response.ecm_summary`); there is no model to run. Each pulse is a fit unit; where the rests between a block's pulses
fall into two clearly separate groups (the longest at least 3 times the shortest) the pulses joined by the short rests
form one unit of at most 4. Every unit of the file is fitted; there is no cap on their number. Every record names its `method` and, when
that is not the main one, its `fallback_reason`.

**Main method, `relaxation_closed_form`**, for one pulse following a rest:

- `r_dc_0_1s` is calculated following Naylor Marlow, Chen and Wu (2024), [Degradation in parallel-connected
  lithium-ion battery packs under thermal gradients](https://doi.org/10.1038/s44172-023-00153-5), using
  [`Calculate_HPPC_Resistance_Corr.m`](https://doi.org/10.5281/zenodo.10207731). The rest baseline is the mean
  of the rest samples in the last 2 s before the step began; a rest with no sample there (sparse logging) gives
  its last sample, and the record flags `rest_baseline_last_sample_only`. The script averages the last 11 rest
  samples (`rest.V(end-10:end)`), which span about 1-2 s at the 0.1-0.2 s rest logging of its own data
  (`1S2P_Deg_1106_HPPC_000_Cyc`); BFL keeps that time, not the count. The record gives the number of baseline
  samples, the rule (`rest_window` or `last_rest_sample`) and the gap from the last of them to the step. Voltage and current are linearly interpolated at 0.1 s
  (an exact sample can be used directly), then the voltage change is divided by the current change.
  The samples must be on the current plateau and at most 0.2 s apart. The step clock must agree with
  elapsed test time, or the rest and pulse must share the timestamp at the edge. The record gives
  the clock, bracket and baseline. A missing bracket produces a reason and no fixed-time value.
- `R0` is the effective series resistance after subtracting the fitted branches' contribution at 0.1 s,
  `sum_k R_k (1 - exp(-0.1 / tau_k))`. The finite-time DC resistance is retained independently of the
  fit outcome. For a multi-pulse unit it describes the first pulse.
- Where no samples bracket 0.1 s (`dcir_time_not_bracketed`, `dcir_bracket_wider_than_0_2_s`), `R0` is anchored
  instead at the first sample on the current plateau after which the voltage moves by at most a quarter of the step
  so far (`ecm_first_sample_settle_fraction`; some cyclers log the first sample of a step with the new current but
  a voltage part-way). The step is taken against the same rest baseline and step clock, and the branches' share is
  subtracted at that sample's time. The record gives `r0_anchor` (`dc_resistance_0_1s` or `first_valid_sample`),
  `r0_anchor_s` and, for the first sample, `r0_anchor_sample` with the uncorrected step. `r_dc_0_1s` is not
  backfilled. The later the anchor, the more polarization faster than the resolved branches `R0` absorbs: on
  real HG2 and HiNa pulses, re-anchoring at 0.2 s instead of about 0.1 s raised `R0` by a median of 2.8 % and 0.6 %.
- Each branch is read from the relaxation after the pulse: `v(s) = v_inf + sum_k b_k exp(-s / tau_k)` with
  `b_k = I R_k (1 - exp(-T / tau_k))` for a pulse of duration `T` and current `I`, so `R_k = b_k / (I (1 - exp(-T / tau_k)))`
  and `C_k = tau_k / R_k`. The linear terms are solved exactly on a grid of time constants and the result is refined by
  least squares; the standard errors come from the covariance of that fit. The open-circuit voltage is constant in the
  rest, so no OCV slope and no capacity are needed.
- A rest that the cycler logged as several programme steps is one rest: the relaxation window (up to 600 s) and the
  rest-before check span every piece (`rest_after_s`, `rest_after_pieces`, `rest_before_s`).
- A branch must have been charged by the pulse to at least 5 % of its steady-state voltage, `1 - exp(-T / tau_k)`
  (`ecm_min_branch_excitation`; recorded as `branch_excitation`): below it the resistance is the fitted amplitude
  multiplied by twenty or more. A 10 s or 18 s pulse cannot identify a branch of several hundred seconds.
- Where the pulse follows a rest of at least 30 min (`ecm_ocv_anchor_min_rest_s`) after a step of its own
  direction, `ocv_anchor` gives the OCV the relaxation tends to from measured values (rest-end voltage plus the OCV
  slope of the pulse's branch times the charge of the pulse), and a provided order reports
  `unresolved_overpotential_mv` and `r_unresolved_min`, a lower bound on the resistance of processes slower than the
  window. See [relaxation-peel.md](relaxation-peel.md).
- The parameters must also reproduce the pulse they were read from: at the last sample on the plateau, the measured
  voltage less the relaxed voltage must equal `I R0 + sum_k I R_k (1 - exp(-t / tau_k))` within 10 %
  (`ecm_pulse_end_error_max`; recorded as `pulse_end_error_fraction`, `pulse_end_error_mv`, `pulse_end_observed_mv`).
  An order that fails this check is unavailable with `pulse_end_not_reproduced`. A passing check can still
  leave faster polarization unresolved and absorbed by the effective series resistance.

**Alternative, `pybop_thevenin`**, only where the closed form cannot be applied: a chain of pulses (the second does not
start from rest; `fallback_reason: multi_pulse_unit`), no `R0` anchor (neither 0.1 s nor a settled first sample), a window with too few finite samples, or a numerical failure of
the closed form for the first order (`closed_form_failed: ...`). The unit is simulated from the relaxed state with
`pybamm.equivalent_circuit.Thevenin` and fitted with `pybop.Problem` (RMSE cost, `SciPyMinimize`), from three starts,
with the open-circuit voltage slope read from the state-of-charge basis. The observed voltage step over the current
step of the unit sets only the scale of the starting values and search bounds (0.01 to 3 times it). `--ecm-fit pybop`
asks for PyBOP alone (the closed form is then not run), `--ecm-fit closed_form` for the closed form alone (a chain is
then not provided, with `multi_pulse_unit`). A closed-form result of "not determined" is final: it is not sent to PyBOP
for a second opinion.

An order is provided only when every parameter is determined: no value is at its bound; the rest before the pulse is at
least 3 time constants and the relaxation window at least 2; the branch exceeds 3 times the voltage noise; the relative
RMSE is at most 0.1; for the closed form, the relative standard errors are at most 0.25
(`ecm_closed_form_max_relative_se`), the pulse-end check passes and the `R0` anchor plus one sample interval is
at most 0.1 of the fastest time constant (`ecm_r0_latency_to_tau_max`); for PyBOP, the three starts agree; and, for the second order, the RMSE is
at least 15 % below the first order's. An order that fails gets `not_computable` metrics, no stored value, and
`not_provided_reasons` (for example `branch1:at_parameter_bound`, `branch2:rest_before_shorter_than_3_tau`,
`R0:dcir_anchor_not_early_against_resolved_tau`, `no_gain_over_first_order`). The per-file `response.ecm_summary` counts
units fitted and orders provided, the units by method and the fallback reasons.

A parameter is the pulse's effective value for the window fitted. A first-order fit of data that need two time
constants returns effective values, and over a window of about 50 s it cannot be told apart from a true first-order
cell. These are not physical electrode parameters. All thresholds are provisional and await domain review.

## Long relaxations: the two-window peel

Every constant-current step followed by a rest of at least 1200 s (`relaxation_peel_min_rest_s`) gets a
`response.relaxation_peel` record, and the file a `response.relaxation_peel_summary`: the OCV (last rest sample), a
slow branch from the late window (240-600 s) and a fast branch from the early window (0-12 s) of the relaxation, and R0
at turn-off, following Hentunen, Lehmuspelto and Suomela (2014). Each branch's resistance divides its amplitude by the
measured current before the turn-off, weighted by what is left of its charge (the paper's eq. 22 for a single step from
rest), so the pulses before an HPPC SOC step are counted. This reads the SOC steps of HPPC tests, GITT steps and tests
built like the paper's; the HPPC pulses themselves stay with the closed form. Method, checks, the pulse protocols of
Battery Data Commons and results on real data: [relaxation-peel.md](relaxation-peel.md).

## Using it

```bash
bfl analyze cell.parquet --output-dir out --nominal-capacity-ah 5 --voltage-limits-v 3.0 4.2
bfl analyze cell.parquet --output-dir out --ecm-fit off          # structure and state of charge only
bfl analyze cell.parquet --output-dir out --ecm-fit pybop        # the alternative method alone
```

The main method needs no extra. PyBOP is the optional `ecm` extra (`pip install "battery-feature-lab[ecm]"`); without
it, a unit that needs it (a chain of pulses) says `pybop_not_importable` and nothing else changes. The `ecm` and `eis`
extras do not install together.

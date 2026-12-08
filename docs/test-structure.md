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
one-sample step a cycler logs when a discharge reaches its cutoff) are not a titration. A low-rate run
(`operation.low_rate_run`) holds at least 80 % of the capacity at C/10 or less.

## State of charge

The basis is measured, not assumed. A *large* charge (at least half the nominal capacity, or half the largest run
when none is given) that ends at the cell's upper cutoff voltage sets 100 %; a large discharge that ends at its lower
cutoff sets 0 %. A 10 s charge pulse that touches the upper voltage at high state of charge is not a full charge.
Between anchors the state of charge follows the cumulative charge. Capacities are the net charge between the
*nearest* anchors of opposite states (the last of one state, the first of the next), charge and discharge
separately: where a cell is fully charged, partly used and fully charged again, only the charge from the empty cell
to the first full charge measures the capacity, and the use in between is counted with the measured capacity until the
next anchor resets the state. The reference capacity is the median measured discharge capacity (else charge, else the
nominal capacity, else the largest run).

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

Sources are kept apart: `gitt` (the rest voltages after each step), `low_rate` (the mean of the charge and discharge
branches where both exist) and `pulse_rest` (the rests before the pulses). The first present of that order is used
for the slope and the fits; `--ocv-source` overrides it. Each is a `response.ocv_source` record.

## Equivalent circuits

Each pulse is a fit unit; where the rests between a block's pulses fall into two clearly separate groups (the longest at least 3 times the shortest) the pulses joined by the short rests are fitted together as one unit of at most 4.
BFL selects up to 40 units evenly across the file. The default fits the analytical first- and
second-order Thevenin response to a single pulse and its following rest. It uses the local OCV
slope to account for the change in SOC. If a unit contains chained pulses or both analytical
optimizations fail, the default can use PyBOP when installed.

For each selected unit, BFL evaluates `r_dc_0_1s` on the first pulse using the calculation in
[Naylor Marlow, Chen and Wu's analysis archive](https://doi.org/10.5281/zenodo.10207731).
On the verified instrument step clock it interpolates voltage and current independently
between the samples immediately either side of 0.1 s. An exact sample can be used directly.
BaSyTec's retained `t-Step[s]` channel can provide the clock when the normalized clock fails
verification. The pulse search can use its recorded charge, discharge and pause commands to
identify the step edges, with the measured plateau current as a direction check.
The rest baseline is the mean of the last eleven samples, matching the inclusive MATLAB indices.
BFL divides the voltage change from that baseline by the corresponding current change.
The checkpoint records both sample times and requires an observed stable-current bracket at most
0.2 s wide. A pulse whose first sample was at 0.1002 s has no bracket for 0.1000 s.

When this observation is available, the analytical fit matches the OCV-corrected resistance
at 0.1 s. The sum of the RC branch contributions at 0.1 s is subtracted to obtain the fitted
series resistance. The measurement and fitted series resistance are separate metrics. The
pulse and recovery can still be fitted when the checkpoint cannot be observed. Without a
verified step clock, the fit identifies that it used the first current sample as its time origin.

An order is provided only when every parameter is determined: three starts agree; no value is at its bound; the rest
before the pulse is at least 3 time constants and the window at least 2; the branch exceeds 3 times the voltage noise;
the relative RMSE is at most 0.1; and, for the second order, the RMSE is at least 15 % below the first order's. An order
that fails gets `not_computable` fitted parameters and `not_provided_reasons` (for example
`branch1:at_parameter_bound`, `branch2:rest_before_shorter_than_3_tau`, `no_gain_over_first_order`). The per-file
`response.ecm_summary` counts units fitted and orders provided, with the reasons.

A parameter is the pulse's effective value for the window fitted. A first-order fit of data that need two time
constants returns effective values, and over a window of about 50 s it cannot be told apart from a true first-order
cell. These are not physical electrode parameters.

## Using it

```bash
bfl analyze cell.parquet --output-dir out --nominal-capacity-ah 5 --voltage-limits-v 3.0 4.2
bfl analyze cell.parquet --output-dir out --ecm-fit pybop        # optional PyBOP backend
bfl analyze cell.parquet --output-dir out --ecm-fit off          # structure and state of charge only
```

The analytical backend uses SciPy in the base installation. Install the `ecm` extra
(`pip install "battery-feature-lab[ecm]"`) for PyBOP. An order requiring it records
`pybop_not_importable` when it is unavailable. The `ecm` and `eis` extras do not install together.

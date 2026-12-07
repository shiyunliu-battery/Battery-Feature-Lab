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
pulses are all pulse tests when they repeat, and one stray step of any length is not. Steps that fail say why in
`operation.rejected_steps` (`current_not_constant`, `fewer_than_3_steps_of_equal_duration`,
`moves_more_charge_than_a_pulse`, `not_followed_by_rest`, and so on).

Pulses are grouped into blocks; a block ends where more than 30 % of the capacity moves between two pulses
(cycling between two reference tests). Each block (`operation.pulse_block`) records its pulse count, durations,
currents, rests, state-of-charge levels (5 % bins), and where it sits: cycle index, cumulative throughput and
equivalent full cycles at its start.

GITT (`operation.gitt`) is a run of at least 5 regular steps that each move 0.5–25 % of the capacity, each followed by a
rest at least half as long, outside the pulse blocks. A low-rate run (`operation.low_rate_run`) holds at least
80 % of the capacity at C/10 or less.

## State of charge

The basis is measured, not assumed. A charge that ends at the cell's upper cutoff voltage sets 100 %; a discharge that
ends at its lower cutoff sets 0 %; between anchors the state of charge follows the cumulative charge. Capacities
are the net charge between opposite anchors, charge and discharge separately; the reference capacity is the median
measured discharge capacity (else charge, else the nominal capacity, else the largest run).

Whether an end voltage is the cell's cutoff is decided from the limits given (`voltage_limits_v`, or
`--voltage-limits-v LOWER UPPER`) with a tolerance of 0.02 V. Without limits they are inferred only when at least two
large runs end at the same voltage; otherwise the record says `not verified` and no run anchors the scale
(`operation.soc_basis`, `cutoff_confirmation`).

## Open-circuit voltage

Sources are kept apart: `gitt` (the rest voltages after each step), `low_rate` (the mean of the charge and discharge
branches where both exist) and `pulse_rest` (the rests before the pulses). The first present of that order is used
for the slope and the fits; `--ocv-source` overrides it. Each is a `response.ocv_source` record.

## Equivalent circuits

Each pulse is a fit unit; where the rests between a block's pulses fall into two clearly separate groups (the longest at least 3 times the shortest) the pulses joined by the short rests are fitted together as one unit of at most 4.
BFL fits a first- and a second-order Thevenin circuit with PyBOP (`pybamm.equivalent_circuit.Thevenin`, `pybop.Problem`
with an RMSE cost, `SciPyMinimize`), from the relaxed state before the pulse, with the open-circuit voltage slope read
from the state-of-charge basis. At most 40 units per file, evenly chosen. No ΔV/ΔI computation is involved.

An order is provided only when every parameter is determined: three starts agree; no value is at its bound; the rest
before the pulse is at least 3 time constants and the window at least 2; the branch exceeds 3 times the voltage noise;
the relative RMSE is at most 0.1; and, for the second order, the RMSE is at least 15 % below the first order's. An order
that fails gets `not_computable` metrics, no stored value, and `not_provided_reasons` (for example
`branch1:at_parameter_bound`, `branch2:rest_before_shorter_than_3_tau`, `no_gain_over_first_order`). The per-file
`response.ecm_summary` counts units fitted and orders provided, with the reasons.

A parameter is the pulse's effective value for the window fitted. A first-order fit of data that need two time
constants returns effective values, and over a window of about 50 s it cannot be told apart from a true first-order
cell. These are not physical electrode parameters.

## Using it

```bash
bfl analyze cell.parquet --output-dir out --nominal-capacity-ah 5 --voltage-limits-v 3.0 4.2
bfl analyze cell.parquet --output-dir out --ecm-fit off          # structure and state of charge only
```

PyBOP is the optional `ecm` extra (`pip install "battery-feature-lab[ecm]"`); without it, the fit record says
`pybop_not_importable` and nothing else changes. The `ecm` and `eis` extras do not install together.

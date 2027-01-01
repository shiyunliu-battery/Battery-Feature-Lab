# Changelog

## 0.15.6 - 2027-01-01

- Requires Battery Data Steward 0.7.19. Earlier versions could read the modulus as both parts of an impedance table and
  the net charge of a BaSyTec file as its charge capacity. Results from such files should be computed again.
- EIS: read tester exports whose column names only Battery Data Steward knows, such as Zahner Thales lists
  (bdc_000361, bdc_000426) and Metrohm Autolab sweeps (bdc_000441). Intake takes the columns and the sign of the
  imaginary part from BDS and records it (`columns_identified_by`). It asked for a manual mapping before. Columns
  whose headers name no unit are still refused; the message now says which columns they are.
- EIS: a table written by `bds.convert_eis` is no longer refused as ambiguous when the tester recorded its own phase
  (`Zphz` of Gamry and Arbin exports; bdc_000015, bdc_000250).
- EIS: a phase column named `-Phase` is negated before the magnitude and phase are converted, and `°` in its header
  counts as degrees. The sign of the imaginary part was wrong for such a column.

## 0.15.5 - 2027-01-01

- A file without step numbers is cut the same way by `identify()` and by the analysis, so the phases of the evidence
  are the steps `identify_steps()` names. They were cut by two rules: an 8 h square wave of ±3.75 A (bdc_000100) was
  one dynamic block for the first and about 345,000 phases for the second.
- Constant-current pulses with rests between them, as in an HPPC test, are no longer joined into one block
  (bdc_000078: pulses and their rests had become one 160 s rest). Neither are two dynamic blocks with more than 120 s without
  records between them (`dynamic_bridge_s`).
- Without step numbers, one noisy row no longer ends a rest or a pulse, and the rows in which the current rises, falls
  or overshoots for less than 1 s are a transition, not a step.
- A numbered step whose current changes between rest, charge and discharge lists its parts (`phases` of a segment):
  a charge that paused is a charge, a rest and a charge (bdc_000398, bdc_000080). The segment itself is unchanged.
- New function `identification.current_phases()` returns these phases of a current and its times.

## 0.15.4 - 2026-12-31

- The rate of a low-rate run (`operation.low_rate_run`) comes from the rated capacity when it is given. It came from the
  capacity measured in the same file, so one 0.199 A check on a 2 Ah cell was a low-rate run while the cell was fresh
  and not once it had aged (bdc_000441). Each record states its basis (`c_rate_basis`). Without a rated capacity,
  the rate uses measured capacity.
- A low-rate run is C/20 or slower (was C/10), so a capacity check at C/10 is no longer read as a pseudo-OCV test
  (bdc_000441). The limit `low_rate_max_c_rate` is 0.0525: C/20 discharges of bdc_000060, bdc_000024 and bdc_000014
  record up to 0.0511 C. Without a rated capacity, a C/20 test of a cold or aged cell can exceed the limit.

## 0.15.3 - 2026-12-26

- Use what the tester records about its steps, where Battery Data Steward reads it (Chroma). Segments and phase
  records carry the loop counter and why each step ended. A short CC-CV taper is no longer taken for constant current.
- A discharge the tester stopped short, or one after a charge it stopped short, is a partial discharge: it does not
  run from full to empty. Files without a recorded reason are read as before.

## 0.15.2 - 2026-12-25

- EIS: a temperature logged at every point of a spectrum no longer refuses the spectrum (BDC bdc_000394). The
  condition records the median, minimum, maximum and number of points. A declared temperature stays the value.
- Updated the development lockfile to Battery Data Steward 0.7.16.

## 0.15.1 - 2026-12-20

- Keep brief current steps distinct from handovers. Use the local recording interval for sufficiently sampled steps and preserve unknown integrals across gaps.

## 0.15.0 - 2026-12-18

- ICA and DVA are now opt-in for time-series analysis. Use `run_ica=True` or
  `run_dva=True` in Python, or `--ica` or `--dva` with `bfl analyze`. Both options
  can be combined. Unrequested curves are omitted from the evidence and summary.
- Enabling ICA can still cause excessive memory use in PyProBE on some recordings (see #52).

## 0.14.3 - 2026-12-17

- Preserve recorded precision and report positive sampling intervals, ties and
  the last interval separately. Identify the source records of isolated long intervals.
- Take medians and differences of recorded values in decimal. Step origins, heads,
  tails, sample spans, counter changes and drafted current and voltage levels keep the
  precision written in the export, without binary noise (1.500094, not 1.5000939999999998).
- Catalogue segments add `first_record_s`, `last_record_s` and `start_basis`. A step-clock
  start can precede the first record; `duration_s` is exact.
- Evaluate constant-current and constant-voltage filters independently. A failed
  filter reports a null count and an error. A successful empty filter reports zero.
- Use validated tester step clocks for interval boundaries. Numbered steps split on a
  cycle change, preserving repeated drive profiles in the same recording.
- Integrate same-direction samples within verified steps by trapezoids. Keep the
  previous hold and the sample-only integral available for comparison. Expose the
  unlogged head, handover and baseline for directional counter changes.
- Keep repeated pulse groups distinct and expose the pulse start record and
  rise time even when the 0.1 s DC resistance is unavailable.
- Clear obsolete conversion reports when an output directory is reused.
- Keep a numbered tester step whose current is dynamic, by the rule `identify()` uses, as one
  `dynamic` phase per tester run. A drive cycle is no longer cut at every change of direction
  or stop. Window summaries count it as active time and report `dynamic_fraction`.
- Compare charge and discharge integrals with paired tester readings
  (`integral_minus_counter_fraction`). Flag `integral_differs_from_tester_counter` beyond 5 %
  and `counter_agreement_floor_ah` (1 mAh). Include the unlogged start for a validated
  step origin with an aligned baseline or zero-current handover. Record the comparison span.
- Report tester counter totals in directional summaries, restarting where a step or cycle
  resets the counter, and flag a direction whose integral disagrees with them.

## 0.14.2 — 2026-12-16

- Pulse detection checks current stability on the plateau after an initial rise.
  The rise can take up to half the step by default. This recovers 26 of 27
  discharge pulses in the LG HG2 Arbin recording. The last discharge pulse
  reaches the voltage limit and remains excluded. The 0.1 s resistance still
  requires the current to have reached the plateau by 0.1 s. Pulses report
  `rise_samples` and `rise_s`. Blocks report `pulses_with_current_rise` and
  `longest_current_rise_s`.
- The formal BDF adapter preserves extra source columns and metadata sidecars
  with readers that support them. It rejects backwards elapsed time.

- Rest evidence includes `attributes.end_window_record_ranges`, the inclusive
  source records selected for the final voltage drift after filtering non-finite
  samples and retaining the last sample at each test time.

- Analysis record IDs and links use `all` for a null cycle scope, including
  unavailable records. Numbered cycles (including zero) and the JSON
  `cycle_scope` value are unchanged. Regenerate evidence and downstream
  references together. Do not mix IDs from different runs.

## 0.14.1 — 2026-12-14

- Fixed the rate of a low-rate run (`operation.low_rate_run`, pseudo-OCV): it is the current of the segment
  that moved most of the run's charge, not of its first segment. A tester may log a sample or two at a few
  milliamperes under a step of its own before a step's current is reached (an Arbin step of one sample, 0.12 s,
  at -2.6 mA before a 2 A discharge); the run's rate was that sample's, so a C/5 discharge of a 10 Ah cell was
  recorded as 0.000245 C and the file as a pseudo-OCV test. Runs carry `main_current_a` beside `first_current_a`.

## 0.14.0 — 2026-12-14

- Added programme identification from BDS frames, repeated-step proposals, test
  detection with evidence and an optional in-memory `AnalysisResult.programme` view.
  The existing waveform, pulse resistance and EIS artifacts are unchanged.
- Added `bfl.identify`, `bfl.identify_steps`, `bfl.detect_tests` and `bfl.test_structure`
  for use by downstream catalogues. Missing or non-finite step, cycle and record
  IDs follow the same fallback rules. Known integer record IDs retain their precision.
- Updated the development lockfile to Battery Data Steward 0.7.11.

## 0.13.0 — 2026-12-13

Breaking: BFL no longer fits equivalent circuits or builds open-circuit-voltage curves. The only pulse resistance
is the DC resistance at 0.1 s, now a record of its own for every pulse.

- New `response.pulse_dc_resistance`, one record per accepted pulse, charge and discharge alike, with `r_dc_0_1s`:
  voltage and current interpolated at 0.1 s after the step began, against the rest baseline (Naylor Marlow, Chen
  and Wu 2024). Where no two samples on the plateau bracket 0.1 s within 0.2 s the value is `not_computable` with
  the reason; no other time stands in for it. `response.pulse_dc_resistance_summary` counts the pulses by
  direction, those with a value and the reasons for the others. Until now `r_dc_0_1s` was a metric of
  `response.ecm_fit` and was given for the first pulse of each fit unit only.
- The rest baseline is the rest samples in the last 2 s before the step, not the last 11 samples. Naylor Marlow,
  Chen and Wu's script averages 11 samples, about 1-2 s of their 0.1-0.2 s rest logging; at other rates the same
  count meant another time (90 s at 10 s logging) or refused a rest logged sparsely (LG HG2 at 45 °C: 6 samples in
  240 s). A rest with no sample in the window gives its last sample, flagged `rest_baseline_last_sample_only`.
  `too_few_rest_samples_for_dcir_baseline` is gone.
- Removed: equivalent-circuit fits (`response.ecm_fit`, `response.ecm_summary`; the closed-form relaxation fit and
  the PyBOP fit, with `R0`, `R1`, `C1`, `tau1`, `R2`, `C2`, `tau2` and `r_unresolved_min`), the `ecm_fit` option
  (`--ecm-fit`), the `ecm` extra (PyBOP) and the `ecm_*` policy keys, now unknown keys that are refused. The
  plateau tolerance of the 0.1 s samples is `dcir_plateau_tolerance` (0.05, as `ecm_plateau_tolerance` was).
- Removed: open-circuit-voltage sources (`response.ocv_source`: the low-rate, pulse-rest and GITT curves and the
  choice among them) and the `ocv_source` option (`--ocv-source`). `response.gitt_ocv`, the last rest sample of each
  GITT step as measured, stays.
- Analysis policy `bfl.analysis-policy/0.6`.

## 0.12.0 — 2026-12-09

Breaking: the stand-alone terminal resistance records are removed (below), and a BDS handoff whose current direction
is not established is refused.

- Require Battery Data Steward 0.7.9 or later (`>=0.7.9,<0.8`). It detects Arbin MITS Pro exports with spaced
  headers, so their charge-positive convention is known, and maps Arbin's DC internal resistance. The development
  lock holds BDS 0.7.9.
- BDS handoff: current must be shown charge-positive, by the source convention (BDS adapter, mapping profile or
  status column) or by BDS's adjacent-pair voltage check agreeing with high confidence; BFL now runs that check.
  Otherwise the run stops with `current-sign-unverified`, and a check that finds the voltage moving against the
  current stops it with `current-sign-contradicted`; nothing is written to the output folder. A formal BDF input
  with a BDS conversion report beside it is held to the same rule.
- Reported cycle capacity (`docs/api.md`): with BDS `read_cycle_summary`, native Neware `Cycle` worksheets become
  `response.reported_cycle_capacity` records, compared with the sample integral where cycle and clock bounds match;
  `cycle_summary=` / `--cycle-summary` pairs a summary table with preprocessed samples, and
  `analyze_cycle_summary` / `bfl analyze-cycle-summary` reads a summary-only source. Source clock ties are kept.
- An empty directional capacity column (a one-direction BDS export's placeholder) counts as absent.
- ICA/DVA uses PyProBE's LEAN histogram without its uninitialized reciprocal values. Empty bins
  contribute zero to smoothing and are omitted from the reported curve and peak search.
- BDS report locations are recorded as portable file names.
- Pulse ECM (`docs/test-structure.md`): where no samples bracket 0.1 s, the closed form anchors `R0` at the first
  settled sample on the current plateau (`r0_anchor: first_valid_sample`, its step time in `r0_anchor_s`, the raw
  step in `r0_anchor_sample`; settled: the next sample moves by at most `ecm_first_sample_settle_fraction`, 0.25, of
  the step so far) instead of falling back to PyBOP. `r_dc_0_1s` stays unavailable there. The latency rule against
  the fastest resolved time constant applies to either anchor (`R0:first_valid_sample_not_early_against_resolved_tau`).
  On an Arbin HiNa 10 Ah pulse file and an LG HG2 HPPC file, whose first pulse samples are logged 0.2 to 1 ms after
  0.1 s, the provided fits rise from 0 to 31 and from 2 to 39 of 80; a Neware pack with a bracketed 0.1 s is unchanged.
- GITT (`docs/test-structure.md`): each titration is its own `response.gitt_ocv` table, from the rest before
  step 1 to the rest after the last step, with charge since step 1, SOC where the file has a basis, rest duration
  and end-of-rest drift; charge and discharge titrations are no longer interleaved in `response.ocv_source:gitt`,
  which, like `low_rate`, averages the two branches. A rest split into several programme steps is one rest.
  The rest voltage is the last sample (was the median of the last 5 %), as in PyProBE, cellpy and the DLR authors'
  published table. Without anchors or a nominal capacity the reference capacity is the largest swing of the net
  charge (was the largest single run, one titration step in a titration-only file).
- Test structure without a declared protocol (`docs/test-structure.md`): `operation.pulse_block` (repeated
  equal-duration steps from rest, of any length; a single step is not a pulse test), `operation.gitt`,
  `operation.low_rate_run`, and `operation.rejected_steps` with the reason each candidate failed.
- State of charge from measured capacity: `operation.soc_basis` anchors 100 % at a charge that reaches the
  cell's upper cutoff and 0 % at a discharge that reaches the lower one, charge and discharge capacities
  separately. Limits come from `voltage_limits_v` (`--voltage-limits-v`) or are inferred only where large runs
  end at the same voltage; otherwise `not verified`. Only large runs (`soc_anchor_min_run_fraction`, 0.5 of the
  nominal or largest run) anchor; capacities are measured between the nearest opposite anchors; the last sample
  of a run is not held across a slower-sampled rest; charge and discharge capacities that differ by more than
  5 % (`capacity_agreement_fraction`) are flagged. GITT steps must start from rest, have at least 3 samples and
  follow each other.
- Open-circuit voltage sources kept apart (`response.ocv_source`: `gitt`, `low_rate`, `pulse_rest`;
  `ocv_source` / `--ocv-source` picks one).
- First- and second-order equivalent-circuit parameters (`response.ecm_fit`, `response.ecm_summary`) and independent
  0.1 s DC resistance (`r_dc_0_1s`) with the source clock, interpolation samples and rest baseline. The default
  `relaxation_closed_form` fit uses the 0.1 s checkpoint for effective `R0` and the post-pulse relaxation for
  the branches. It requires a converged fit, identifiable parameters and agreement at the pulse end.
  PyBOP (optional `ecm` extra) is the alternative for a chain of pulses, an unavailable checkpoint,
  insufficient samples or a numerical failure. Each record carries `method` and
  `fallback_reason`. `ecm_fit` / `--ecm-fit` is `auto`, `closed_form`, `pybop` or `off`. An order is provided only
  when every parameter is determined; otherwise it has no stored value and carries its reasons.
- Retain measured voltage targets separately from the simulation current input. Mark inferred SOC windows and
  ambiguous pulse termination so downstream consumers can distinguish their evidence. The detection thresholds
  are provisional.
- Removed (breaking; `bfl.analysis-policy/0.4`): the old stand-alone resistance from a terminal voltage
  change over a current change or fixed a pulse duration. `response.current_step`, `response.current_step_summary` and
  `response.pulse_resistance` (PyProBE `pulsing.get_resistances`) are no longer written, `apparent_dc_resistance_*`
  metrics are gone, and so are `analyze_current_steps`, `analyze_current_step_summary`, `analyze_pulses`,
  `AnalysisConfig.pulse_resistance_times_s` / `analyze(pulse_resistance_times_s=...)` / `--pulse-resistance-time-s`,
  the policies `current_step_*` (rest 60 s, pulse at most 60 s, ...) and `mode_pulse_max_duration_s` /
  `mode_adjacent_rest_min_s`, and the operation mode `pulse_like` (a segment of at most 60 s beside a rest of at
  least 60 s); such segments are `constant_current_like` or `dynamic_current` as their current says, and a pulse test
  is found only by `operation.pulse_block`. `current_step_plateau_cv_max` is now `step_plateau_cv_max` (it only
  defines a constant-current plateau for the test-structure search). The new fixed-time DC resistance and the effective
  ECM series parameter are reported separately. Evidence from earlier versions keeps its records; they
  are not migrated.
- `bfl.analysis-policy/0.5`: new keys `ecm_plateau_tolerance` (0.05),
  `ecm_pulse_end_error_max` (0.1), `ecm_closed_form_max_relative_se` (0.25) and `ecm_r0_latency_to_tau_max` (0.1);
  `ecm_start_count` and `ecm_start_agreement_factor` apply to PyBOP only.

## 0.11.2 — 2026-12-07

- Require Battery Data Steward 0.7.8 or later (`>=0.7.8,<0.8`; before, `>=0.7.0`). BDS 0.7.8 records the
  requested and effective current signs and keeps measured current when a conversion is unverified, traces
  NEWARE clock columns to their inputs, runs sampling checks on positive intervals when equal timestamps
  are the only non-increasing ones, and adds readers for BioLogic PEIS `.mpr` version 11, Digatron, Gamry
  and Scienlab exports. BFL's code is unchanged: its tests pass on BDS 0.7.8, and five raw tester exports
  (Maccor, BioLogic, Elektro-Automatik, Neware, Arbin) give the same analysis results as with BDS 0.7.6
  and 0.7.7 through Battery Context.
- The development lock holds BDS 0.7.8 (it held 0.7.2), so CI tests the release's own dependency.

## 0.11.1 — 2026-12-02

- Fix: a probe frequency equal to a measured frequency (within a relative 1e-12) takes that point's
  impedance. Interpolation needed a measured point on each side of the probe, so a spectrum of one point
  (a single-sine record from `analyze_eis_time_domain`) had no probe value even at its own frequency. A
  probe at any other frequency of such a spectrum still has no value, with the same reason as before.
- `analyze_eis_time_domain` writes `time_domain_report.json` when no record of the input gives a
  spectrum: each record's reason, the input digest and `"spectra": null`. It then raises
  `NoSpectrumComputed`, a `ValueError` as before, which carries the report and its path. Before, it
  raised without writing anything, so a caller that processes several files could not keep the reasons
  as evidence or tell this case from other errors without matching the message.
- `analysis_validation.json` of an EIS run names the table it read (`source`: file name and sha256, as
  `analysis_metadata.json` records it). A reader that keeps only the validation, the results and the
  conversion report can bind the results to their input without the larger metadata file.

## 0.11.0 — 2026-12-02

- `eis_conversion_report.json` records, for each spectrum, the values of the grouping columns that name
  it in the source (`spectra[].source_group`, e.g. `{"cycle number": "1.00000"}`). Without a recorded
  `Spectrum_ID`, the spectrum's identifiers are digests of those values, so a reader could not tell which
  source sweep a record describes.
- Fix: read the BDF labels Battery Data Steward 0.7.1 and later write (`Step ID`, `Record Index / 1`,
  `Temperature T1 / degC`). BFL mapped only the earlier labels (`Step Count / 1`, `Step Index / 1`,
  `Surface Temperature T1 / degC`), so with BDS 0.7.2 the cycler step, the record index and sensor T1
  did not reach the analysis: phase segments were cut from the current alone and a configured
  `temperature_column="temperature_t1_deg_c"` failed as absent. Both label sets are read; when a
  table carries both for one column, the current label is used.
- `analyze` and `bfl analyze` take `rest_current_threshold_a` (`--rest-current-threshold-a`), the
  largest current magnitude treated as rest; the default is unchanged (1e-4 A). Without a source
  step-type column, phase segments are cut where the current crosses this threshold, so a file whose
  rest current reads a few milliamps (a large cell on a high-range channel) was split into one segment
  per noise crossing; the value was already recorded in each record's parameters but could not be set
  from the public API.
- New `analyze_eis_time_domain` (and `battery_feature_lab.eis.timedomain`): impedance spectra computed from
  time-domain records of a periodic excitation (multisine or single sine). Each record (the whole table, or one
  value of `group_columns`) is cut into whole periods of `1 / fundamental_hz`; the impedance at each excited
  harmonic is the ratio of the period-averaged voltage and current spectra, with its standard deviation from two or
  more periods (first order, with the current-voltage covariance). The excited lines are declared or detected from
  the current; the median voltage at the lines that are not excited (odd and even separately), relative to the
  excited ones, and a voltage signal-to-noise ratio are reported. A straight line can be removed from current and
  voltage over the window first (`detrend="linear"`), and its slope is reported. A record that is not uniformly
  sampled, whose period is not a whole number of samples, or that holds no whole period after `skip_periods` gives
  no spectrum and the reason. The spectra (`time_domain_spectra.csv`) and their report (`time_domain_report.json`,
  `bfl.eis-time-domain/0.1`, with the digests of the input and the table) are written beside the six artifacts of
  `analyze_eis`, which receives every other keyword argument.

## 0.10.0 — 2026-11-26

- **Breaking:** require `battery-data-steward>=0.7.0,<0.8` and import its renamed package
  `battery_data_steward` (previously `battery_data_standard`). BDS 0.7.0 no longer ships the
  old package, so BFL 0.9.0 could not run with it. The retired `battery-data-standard`
  distribution is no longer supported: BFL refuses to run while it is installed, and CI
  drops the legacy-provider job. Use a fresh environment when upgrading.
- Fix: `analyze_eis` no longer rejects EIS tables written by Battery Data Steward. BDS
  0.6 and 0.7 write `Zim_exp_Ohm` together with `-Zim_exp_Ohm`, which intake treated as
  "Ambiguous EIS columns". An imaginary column beside its negation is now accepted when
  every row agrees after the sign change, and the unsigned column is used (recorded in
  `eis_conversion_report.json` under `columns.imaginary`). A disagreeing pair, or any
  other multiple match, still requires an explicit mapping.

## 0.9.0 — 2026-11-15

- Require `battery-data-steward>=0.6.0,<0.7`, which includes the unambiguous date
  export needed to preserve wall-clock timestamps when staged data are read back.

- `response.rest_and_thermal` records (method now `rest_filter_with_interval_descriptors_v2`) gain:
  - `preceding_load_end_voltage` (V): the last voltage of the charge or discharge before the rest;
  - `end_drift_rate` (V/h), with `end_window_sample_count` and `end_window_span`: the least-squares
    voltage slope over the final `relaxation_end_window_s` (default 600 s) of the rest, one sample
    per time stamp, `not_computable` below `relaxation_end_window_min_samples` (default 3);
  - `uncounted_wall_time` (s) and `uncounted_wall_time_interval_count`: wall-clock time inside the
    rest that the test clock did not count, when a wall-clock column is handed over, above the larger
    of `clock_divergence_min_s` (default 120 s) and twice the wall clock's resolution; a positive
    value adds the quality flag `test_clock_pause_within_interval` (and so to the
    `response.relaxation_signature` flags). Without a wall clock the metric is `not_computable`.
- `operation.phase_segment` records (method now `source_step_and_current_phase_segmentation_v2`) carry
  per-segment observations: first/last/min/max voltage; median/min/max current magnitude; capacity
  and energy by previous-sample ZOH over the segment's support (`zoh_capacity`, `zoh_energy`) and by
  the trapezoid rule between its first and last samples (`trapezoid_capacity`, `trapezoid_energy`);
  the source's accumulator at the first and last finite samples and its change, when it does not
  decrease inside the segment; the trapezoid integral minus that change
  (`trapezoid_capacity_minus_reported_change`, `trapezoid_energy_minus_reported_change`); and
  first/last/min/max/mean of the analysis and ambient temperature channels. A directional
  accumulator for the segment's phase is preferred over the undirected source column; the columns
  used are in `attributes.observation_columns`. Missing channels give `not_computable` metrics.
- New numerical helper `integrate_trapezoid`, used only for the accumulator reconciliation.
- New record type `response.capacity_voltage_curve`, one per charge or discharge phase segment. It holds
  voltage against the capacity moved since the segment's first record (trapezoid rule), thinned by a
  vertical-deviation Ramer–Douglas–Peucker pass to within `curve_voltage_tolerance_v` (default 0.5 mV) of the
  samples' linear interpolation everywhere. The record states the bound that holds, the largest deviation
  found and the point count. Above `curve_max_points` (default 1000) points the tolerance is doubled until
  the count fits, and the record is flagged. Curves let two segments, specimens or files be compared without
  their time series.
- **Changed default:** analysis policy `bfl.analysis-policy/0.3` adds `relaxation_end_window_s`,
  `relaxation_end_window_min_samples`, `clock_divergence_min_s`, `curve_voltage_tolerance_v` and
  `curve_max_points`; existing keys are unchanged.
  Every record's `analysis_policy_version` parameter changes accordingly.
- On the Chen et al. (2020) LG M50 files (Zenodo 4032561) the rests after the four validation
  discharges of each cell reproduce the reference analysis's relaxation table (12 rows): identical
  end-of-discharge, first-rest and end-of-rest voltages, end drift within 1e-11 mV/h, and the 45 min
  suspension inside the rest after the C/10 discharge on all three cells. The 23 protocol steps of
  each file map one to one onto phase segments (one more segment holds the single terminal record),
  with the same records, sample counts, currents and voltages as the reference step table;
  `trapezoid_capacity` and `trapezoid_energy` of the 15 discharges equal its values to 1e-14, and
  the reconciliation with the tester's accumulators is within 0.1 mAh and 0.7 mWh.
- The uncounted wall time relies on the wall clock BDS hands over. BDS exports before
  Battery-Data-Steward#18 wrote day-first dates (`06/02/2019 23:58`) as text that BDS then read back
  month-first, so a rest spanning midnight showed a month of uncounted time; stage the input with a
  BDS that includes that fix.

## 0.8.0 — 2026-10-29

This release changes default analysis behaviour (Lin-KK, EIS comparison tolerances and
capacity-evolution grouping); results from 0.7.x runs are not directly comparable for those
records. See the entries marked **Changed default** and the capacity-evolution fix.

- Require `battery-data-steward>=0.5.0,<0.6`, the release that keeps every EIS source column
  during normalization and requires Python 3.11 or newer.
- Fixed: `analysis_evidence.json` (and therefore `analysis_validation.json`) could differ between
  identical runs. PyProBE 2.6's constant-current/constant-voltage filters keep rows within 0.1 %
  of `abs(column).round_sig_figs(4).mode()`. When every rounded value in a mode segment is
  distinct, Polars returns all of them as tied modes in hash order, so each row was compared with
  a reordered copy of the column and `attributes.pyprobe_candidate_rows` changed from run to run.
  BFL now detects this case, does not call the filter, records the count as `null`, and logs a
  `not_invoked` PyProBE call with reason
  `pyprobe_modal_reference_undefined:all_values_distinct_at_4_significant_figures`. Segments with
  a repeated modal value are unchanged. On the Chen et al. (2020) LG M50 cell 02 record, mode
  labels and `analysis_results.json` are unchanged and all six artifacts are byte-identical across
  runs and processes.
- The committed example outputs were generated before this fix and may contain affected counts.
- **Changed default:** Lin-KK now includes a series capacitance (`add_cap=True`). Battery spectra
  usually end in a capacitive or diffusion tail with no low-frequency real-axis intercept, and
  without it the lowest frequencies were flagged as inconsistent: 171 of the 261 Zhang et al.
  (2020) 25C01 state-V sweeps at 0.02 Hz with the old default, none with the new one. Declare
  `kk_options={"add_cap": False}` to restore the previous behaviour; a non-boolean value is
  rejected.
- EIS comparisons gain a `dc_current_a` condition (source column `DC_Current_A`). When either
  spectrum records it, it is gated like the other conditions, so steady-state and operando spectra
  are not compared as the same measurement. When neither does, it is listed in the new
  `unassessed_conditions` attribute and does not change the comparison status.
- **Changed default:** measured temperature and SOC now match within 0.5 °C and 0.01 instead of
  exactly; protocol settings stay exact. Declared `comparison_tolerances` still override, and
  each comparison records its effective `tolerances` and `tolerance_sources`.
- New `comparison_kind="specimen"` compares two cells measured under the same conditions, with
  `cell_id` as the only permitted difference and an interpretation limit on cell-to-cell
  variation. Other kinds still require the same cell.
- Fixed: capacity evolution treated discharges at different rates as repeat measurements because
  its operation signature records only the charge/discharge/rest sequence. Cycle summaries now
  carry the median discharge current and discharge temperature; comparable cycles must also share
  a discharge-current class within `evolution_discharge_current_relative_tolerance` (default 5 %).
  A discharge-temperature spread above `evolution_temperature_difference_max_deg_c` (default
  2 °C) is flagged as `comparable_cycle_temperature_difference_exceeds_policy`. On Chen et al.
  (2020) cell 02 the C/2 and 1C discharges are no longer reported as repeats; the record is
  `not_computable` with reason `no_two_cycles_share_operation_conditions`. The method is now
  `conservative_cycle_level_capacity_evolution_v3` and the policy `bfl.analysis-policy/0.2`.

## 0.7.1 — 2026-10-15

- Migrated the dependency and lock file to released `battery-data-steward>=0.4.0,<0.5`.
- Cycling and EIS reports now record the installed BDS distribution and version.
- Reject mixed legacy/Steward installations before processing because their modules overlap.
- Preserved compatible imports, CLI adapters, report filenames, data formats and historical results.
- Added installed-provider provenance tests and Python 3.11/3.12 CI coverage for both BDS providers.
- Upgrade in a fresh environment; do not install both BDS distributions together.

## 0.7.0 — 2026-10-14

- Adopted `eisfit==0.2.0`. Parameter units now come from eisfit; a fitted parameter without
  a unit is still rejected with `provider_invalid_result:ecm_parameter_units_undeclared`.
- ECM records keep each multistart start's start and final parameters, and report
  `attributes.multistart_near_best` (also in the compact index): the starts whose cost is
  within the eisfit `near_best_rtol` of the best, and each parameter's range across them.
  BFL applies no stability threshold; parameter stability remains `not_assessed`.
- Added `near_best_rtol` to the validated ECM fit options. ECM method parameters no longer
  include figure options, which eisfit 0.2.0 moved out of its fit configuration.
- `main` is the only branch: releases are published by pushing a `v<version>` tag, and the
  GitHub release notes are the version's changelog section instead of the whole changelog.
- The Zhang et al. example outputs remain a BFL 0.6.0 / eisfit 0.1.1 snapshot.

## 0.6.0 — 2026-10-14

- Added an EIS example notebook for the CC BY 4.0 Zhang et al. (2020) dataset. It screens all
  261 state-V spectra of cell 25C01 with Lin-KK, fits and compares six of them under the
  `ageing` gate, shows the comparison gate's outcomes, and adds an optional GPT-5.6 Sol step
  over four input conditions.
- Added an examples index with dataset attribution, layout and running instructions.
- Fixed provenance: every BFL record now reads its provider version from the installed package
  metadata, for example `BFL 0.6.0`. Records produced by 0.5.0 reported `0.4.0` or `BFL 0.4.0`.
- Lin-KK records now report `frequency_of_maximum_residual`, `points_above_residual_limit` and
  `fraction_points_above_residual_limit`.
- A non-finite Lin-KK μ or invalid Lin-KK arrays are reported as
  `provider_invalid_result:lin_kk_mu_not_finite` or `provider_invalid_result:lin_kk_invalid_outputs`,
  with the termination facts retained in `attributes.lin_kk_termination`.
- EIS provider calls record captured console line counts and warnings in `provider_output`,
  with absolute paths in warning messages replaced by `<path>`.
- **Changed contract:** the EIS compact summary is now `bfl.eis-summary/0.2`. Conditions shared
  by every spectrum and interpretation-limit text are stated once at run level, comparisons name
  their spectra instead of repeating condition blocks, and empty time-series member fields are
  omitted. Evidence records are unchanged. On the Zhang et al. example, the compact file shrinks
  from about 31k to 23k tokens.
- Corrected the API reference install ranges, which pointed to 0.4.x, and listed the EIS schemas in the
  documentation index.
- Kept the exact `eisfit==0.1.1` pin and made its integration explicit: named lists of validated
  fit options and tails, a declared unit for every fitted parameter (an undeclared parameter now
  yields `provider_invalid_result:ecm_parameter_units_undeclared` instead of a dimensionless
  value), and a release reference built from the installed eisfit version.
- Kept pyarrow below 26 in the `eis` extra. pyarrow 26 requires NumPy 2 without declaring it, so a
  pip installation of the extra could pair it with the required NumPy 1.26; BFL analysis still
  ran, but importing pyarrow in that environment (for example Polars `to_pandas()` or pandas
  Parquet I/O) failed.
- Added an eisfit contract test that fits a small spectrum for each tail and checks the fields,
  shapes, units and JSON serialisation BFL depends on, and that the installed version matches
  the pin. Documented the eisfit upgrade procedure.

## 0.5.0 — 2026-10-14

- Added an independent `analyze_eis()` API and `analyze-eis` CLI.
- Added BDS-backed spectrum grouping, explicit phase units, source-row
  provenance, condition declarations and retained/excluded row accounting.
- Added versioned Lin-KK diagnostics, released `eisfit 0.1.1` fitting and
  explicit provider-failure records without numerical fallback.
- Added condition-gated repeat, ageing, SOC and temperature comparisons.
- Added modality-specific schemas, a six-artifact EIS evidence contract and
  a CC BY 4.0 real-spectrum regression fixture with attribution.
- Constrained Polars to 1.x for PyProBE cycling and differentiation compatibility.
- Locked the EIS extra to NumPy 1.26 for `impedance 1.7.1` compatibility.

## 0.4.0

- Added the single `bfl.analyze()` API and `bfl analyze` CLI.
- Added independent BDS raw-conversion and optional formal-BDF input adapters over one provider-neutral analysis handoff.
- Added capability-gated time+current analysis; voltage and temperature enrich dependent records without becoming global requirements.
- Added the required PyProBE cycling, pulse-resistance, and ICA/DVA analysis path.
- Added auditable previous-sample ZOH statistics, structural completeness, and comparable-cycle evolution.
- Added compact operating-window, directional energy, phase-conditioned relaxation, and protocol-neutral current-step records for short observations.
- Added explicit current-step rejection counts, reference frames, categorical confidence, and limits that prevent health or mechanism claims from short data.
- Split the downstream contract into a compact results index, tool-grounded metadata, full retrievable evidence, validation, normalized BDF data and the native BDS report.
- Added conservative capacity-aligned voltage profiles, expanded fixed-time relaxation descriptors, explicit analysis-channel overrides and metadata/provenance references.
- Added a reproducible CC BY 4.0 Catenaro–Onori example dataset and an optional GPT-5.6 Responses API notebook step that interprets redacted BDS/BFL JSON without storing API credentials or model output.
- Licensed Battery Feature Lab 0.4.0 under MPL-2.0 while retaining the example dataset's upstream CC BY 4.0 terms.
- Replaced serialized host-local paths with portable filename-and-SHA256 artifact references.

# Pulse protocols, what they can identify, and the two-window relaxation peel

BFL's equivalent-circuit methods are designed for the pulse tests that Battery Data Commons (BDC) holds. This page
records what those tests look like, what a pulse of a given length can and cannot identify, and how BFL reads each
kind of test: the closed-form pulse fit (`response.ecm_fit`, [test-structure.md](test-structure.md)) for HPPC pulses,
and the two-window peel of Hentunen, Lehmuspelto and Suomela (2014) (`response.relaxation_peel`) for long rests after
constant-current steps.

## The pulse tests in Battery Data Commons

BDC release v02.12.2026, records found by `HPPC`, `pulse` and `GITT`. Thirteen records state both the pulse length and
the rest after it (twelve from the record, LG HG2 from its files):

| Kind | BDC record | Pulse | Rest after the pulse | Logging |
|---|---|---|---|---|
| A: short pulse, short rest | bdc_000064 Samsung INR21700-50E | 10 s | 40 s | 1 kHz |
| | bdc_000393 SDSU PL 5545136-2C | 10 s discharge and charge | 40 s; 1 h after each 10 % SOC step | 1 s |
| | bdc_000047 Malaya 18650 set | 10 s | 40 s | not stated |
| | bdc_000102 NREL rapid DC pulse | 10 s | 40 s | not stated |
| | bdc_000078 CALB L173F125A | 30 s | 40 s | not stated |
| | bdc_000083 Shandong sodium-ion | 5 s | 15 s (135 s after the charge pulse) | 0.1 s (file) |
| | bdc_000250 LG HG2 (files) | 10 s | about 40 s; 69 min after each SOC step | 0.5 s in pulses, 60 s in long rests |
| B: short pulse, 5-10 min rest | bdc_000101 Tesla 4680 | 10 s | 300 s | not stated |
| | bdc_000048 CALB L148N58A | 10 s | 10 min | not stated |
| | bdc_000396 CVUT sodium-ion pack | 3 s | 300 s | 1 s |
| C: short pulse, long rest | bdc_000080 Varta CP1654 | 10 s | 2 h | not stated |
| D: long pulse, long rest (the paper's test) | bdc_000425 LFP 2S pack | 10 % SOC per pulse (about 3 min at 2C, 12 min at 0.5C) | 1800 s | 20 Hz |
| | bdc_000105 Imperial 21700 benchmark | 1C for 6 min | 10 min | not stated |

GITT records (bdc_000051, bdc_000266, bdc_000337, bdc_000413 and the GITT files of bdc_000250) are also of kind D.
Several McMaster records (bdc_000014, bdc_000016, bdc_000060; 0.1 s logging) do not state pulse or rest lengths. The
18 s pulses of Naylor Marlow, Chen and Wu (rests of 10 s and 50 s, then a 1440 s SOC step and 1 h) are of kind A; they
were not found in BDC by these searches.

Seven of the thirteen are of kind A and eight use 10 s pulses. Several kind-A tests also hold a long rest after each SOC
step (bdc_000393, bdc_000250, the Wu data), which is a test of kind D in the middle of an HPPC test.

## What a pulse can identify

A pulse of length `T` charges an RC branch of time constant `tau` to `1 - exp(-T / tau)` of its steady-state voltage
`I R`. The resistance is the fitted amplitude divided by that fraction, so any error in the amplitude is multiplied by its
inverse. A rest of length `t` lets `1 - exp(-t / tau)` of the branch relax. For the paper's mean time constants (22 s
and 570 s) and the 90 s branch seen in LG HG2:

| | tau = 2 s | tau = 22 s | tau = 90 s | tau = 570 s |
|---|---|---|---|---|
| charged by a 10 s pulse | 99 % | 37 % | 11 % | 1.7 % |
| charged by an 18 s pulse | 100 % | 56 % | 18 % | 3.1 % |
| relaxed after a 40 s rest | 100 % | 84 % | 36 % | 6.8 % |
| relaxed after a 300 s rest | 100 % | 100 % | 96 % | 41 % |

At 9 A (an LG HG2 discharge pulse) a 4 mOhm branch of 570 s holds 1.6 mV at the end of a 10 s pulse and moves 0.1 mV
in the 40 s rest; a 0.5 mV error in its amplitude is a 3.2 mOhm error in its resistance. No fitting method recovers
such a branch from an HPPC pulse: it needs a longer current step. Hence:

- short pulses (kinds A-C) give R0 and the branches the pulse charges and the rest lets relax; BFL refuses any branch
  the pulse charged to less than `ecm_min_branch_excitation` (5 %), and, where a long rest precedes the pulse, bounds
  what the window leaves unresolved (`r_unresolved_min`);
- long current steps with long rests (kind D, and the SOC steps inside kind-A tests) give the OCV and the slow branch,
  by the two-window peel.

## The closed-form pulse fit

Three changes, all in `ecm_fit.py`:

- **One rest, however many steps.** A rest that the cycler logged as several programme steps is one rest, before and
  after the pulse (`joined_rest`, built on `rest_span`): LG HG2 ends the rest after a charge pulse with a 5 s step, and
  the Arbin sodium-ion files split it into 16 s and 119 s. The relaxation window (up to 600 s) and the rest-before
  check use the whole rest; the records give `rest_after_s` and `rest_after_pieces`. Pulse detection itself
  (`find_pulses`) is unchanged.
- **Excitation.** Each branch's `1 - exp(-T / tau)` is recorded (`branch_excitation`), and a branch below
  `ecm_min_branch_excitation` is not determined (`branchK:branch_excitation_below_min`). The relative standard error
  already refuses a branch that noise makes uncertain; this floor also refuses one where a small bias (an OCV still
  moving, a current-dependent branch) would be multiplied twenty times or more.
- **OCV anchor.** Where the pulse follows a rest of at least `ecm_ocv_anchor_min_rest_s` (30 min, the paper's rest) and
  that rest follows a step of the pulse's own direction, the OCV the relaxation tends to is known from measured values:
  the rest-end voltage (the R0 baseline) plus `dOCV/dSOC * dq / C_ref` along the OCV branch of the pulse's direction.
  The reference capacity cancels, so it need not be measured. A step of the other direction before the rest leaves the
  cell on the other branch of the hysteresis, and no anchor is computed (`direction_reversal_before_the_rest`). For a
  provided order, `unresolved_overpotential_mv` is the fitted relaxed voltage less the anchor, and
  `r_unresolved_min` is that over the pulse current: a lower bound on the summed resistance of processes slower than
  the window, whatever their time constants (a process of resistance `R_s` holds `I R_s (1 - exp(-T / tau_s))
  exp(-s / tau_s)` there, both factors at most one). The record is then flagged `relaxation_incomplete_in_window`.
  The fitted values themselves do not change: they remain effective values for the window.

## The two-window peel (`relaxation_peel.py`)

Every constant-current step followed by a rest of at least `relaxation_peel_min_rest_s` (1200 s) gets one
`response.relaxation_peel` record; `response.relaxation_peel_summary` counts them. With the step's current `I`, its
turn-off at `t0` and the rest samples at `s = t - t0`:

1. **OCV** is the last rest sample (the paper's OCV, and the steady state of Weppner and Huggins).
2. `u(s) = sign(I) (v(s) - OCV)` relaxes as `sum_k U_k exp(-s / tau_k)`.
3. **Slow branch first**: a straight line through `ln u` over the late window (240-600 s) gives `tau_2` and `U_2`
   (eqs. 9-10). BFL fits every sample in the window, weighted by `u^2` so that samples near the noise floor count least;
   through two samples this is the paper's two-point formula.
4. **Fast branch**: the same over the early window (0-12 s) of `u(s) - U_2 exp(-s / tau_2)` (eqs. 12-15). It needs two
   samples there; a rest logged once a minute has none, and then only the OCV and the slow branch are read
   (`fast_branch_unobserved`).
5. `R_k = U_k / E(tau_k)`, `C_k = tau_k / R_k`, with
   `E(tau) = (1 / tau) int i(t') exp(-(t0 - t') / tau) dt'`, the measured current before `t0` weighted by how much of
   the charge it put on the branch is left at `t0`. For one step of length `T` from a relaxed state this is
   `I (1 - exp(-T / tau))`, the paper's eq. 22. The integral also counts the current before the step: an HPPC SOC
   step starts 40 s after a charge pulse, and eq. 22 alone would credit the step with the pulses' charge.
   `history_share` gives the part of `E` that came before the step (flag `excitation_includes_earlier_current` above
   `relaxation_peel_history_share_max`).
6. **R0** `= (u(0-) - U_1 - U_2) / |I|`, with `u(0-)` from a line through the step's last samples carried to the
   turn-off. It needs both branches and a last step sample within `relaxation_peel_r0_max_step_sample_age_s` of the
   turn-off, and it includes every process faster than the first rest samples.

A branch is refused (no value stored, reason recorded) when its window has fewer than two usable samples or no decay,
when the window spans less than `relaxation_peel_min_window_to_tau_ratio` of its time constant, when the late window
starts less than three fast time constants after turn-off or the two time constants are less than a factor two apart
(the paper's own condition), when the branch at the start of its window is below `ecm_min_branch_to_noise_ratio` times
the noise (the scatter about a line over the end of the rest, or the fit residual if larger), or when `E / I` is below
`ecm_min_branch_excitation`. Where the end of the rest drifts more than the fitted branches predict
(`relaxation_peel_end_drift_ratio_max`, and by more than the noise criterion and 0.1 mV over the end window), a slower
process is still relaxing and the record is flagged `rest_end_drift_exceeds_fitted_branches`: the OCV lies beyond the
last sample. The windows are the paper's defaults; below 10 % SOC the paper moves the early window to 5-20 s, which BFL
leaves to the policy.

A time constant read from a window belongs to that window. On the same LG HG2 SOC step, a single exponential over the
whole long rest earlier gave about 90 s; the late window gives about 500 s, as the paper found for its cell (570 s).

## Results on real data

BFL before and after this change, on the files of three BDC records (`bfl analyze`, default policy):

| File | ECM units | Orders 1 and 2 provided, before -> after |
|---|---|---|
| LG HG2 25 °C HPPC (bdc_000250) | 77 | 63, 14 -> 62, 15 |
| sodium-ion pulse 35 °C (bdc_000083) | 230 | 170, 0 -> 126, 0 |
| CVUT sodium-ion pack (bdc_000396) | 86 | 85, 82 -> 85, 81 |

- Of the values provided both before and after, most are unchanged (LG 169 of 256, sodium-ion 330 of 360, CVUT 657
  of 660); the others belong to pulses whose rest after was logged in pieces and now has a longer window (LG: 38
  units, median charge-pulse window 39.5 s -> 40.0 s, at most 3.1 % change). In LG one first order is lost
  (`pulse_end_not_reproduced`) and one second order gained.
- **Sodium-ion charge pulses**: provided 60 -> 16 of 120. Their rest after now runs 135 s, not the first 15 s piece.
  Over 135 s the first order needs a slower branch (median about 6.5 s from its excitation), and the rest before the
  charge pulse is only 15 s, less than three of those time constants: the relaxation still carries the tail of the
  discharge pulse 15 s earlier. The 15 s window had hidden this. Discharge pulses (110 of 110) are unchanged.
- **Excitation floor**: 9 LG, 4 sodium-ion and 1 CVUT second-order fits gain `branch2:branch_excitation_below_min`,
  none as the only reason. In LG and sodium-ion none of them was provided before; in CVUT one 3 s pulse loses its
  second order, refused for excitation and for the rest before together.
- **OCV anchor (LG)**: computed for 37 discharge pulses that follow the 69 min rest after a discharge SOC step (2
  follow a charge and get none). The first order leaves a median 20.0 mV unexplained (7.5-40.0 mV), so
  `r_unresolved_min` is a median 1.65 mOhm (0.70-2.73) beside an R0 of 19.9 mOhm; the second order leaves 11.1 mV
  (2.0-31.8 mV), 1.03 mOhm (0.22-1.75). A 14 mOhm, 90 s process, as the earlier single-exponential fit of the long rest
  suggested, would leave about 9 mV after a 10 s, 9 A pulse and 40 s of rest, which is of this size.
- **Peel, LG HPPC**: 40 SOC steps (1.5 A, about 230 s and 280 s) with 69 min rests logged every 60 s: OCV 40; fast branch 0
  (first rest sample at 55 s); slow branch 19, median 12.6 mOhm (6.0-51.0) and 507 s (354-592). The other 21 have a
  time constant beyond what the 300 s spanned by the window samples can support. The pulses before each step contribute
  a median 18 % of the slow branch's excitation (8-22 %): eq. 22 alone would overstate its resistance by about a fifth.
  11 rests still drift faster at their end than the fitted branches predict.
- **Peel, LG GITT** (bdc_000250, 25 °C): 20 steps (0.73 A, 720 s, 4 h rests, 60 s logging): OCV 20, slow branch 2
  (13.9 mOhm, 503 s), 18 refused for a time constant beyond the window.
- **Peel, sodium-ion**: one relaxation, the 1800 s rest after the full discharge at 2 A, logged densely: all determined
  (R0 43.3 mOhm, R1 33.5 mOhm / 9.6 s, R2 19.6 mOhm / 554 s). It is at 0 % SOC, below the 10 % where the paper moves its
  early window, and the rest still drifts 29 mV/h at its end.
- **CVUT**: no rest of 1200 s; no peel records.

## Not done here

- **The second pulse of a pair.** A charge pulse that starts 15-40 s after a discharge pulse begins with the discharge
  pulse's tail still relaxing; the closed form refuses its slow branches (`rest_before_shorter_than_3_tau`). Subtracting
  that tail by superposition, as the peel's excitation integral does, would recover them.
- **PyBOP units** (pulse chains) get no excitation floor and no OCV anchor.
- **Window choice.** The peel's windows are the paper's; they are policy keys, not fitted to each cell.

## References

- A. Hentunen, T. Lehmuspelto and J. Suomela, "Time-domain parameter extraction method for Thévenin-equivalent circuit
  battery models", IEEE Trans. Energy Convers. 29(3), 558-566 (2014),
  [doi:10.1109/TEC.2014.2318205](https://doi.org/10.1109/TEC.2014.2318205).
- W. Weppner and R. A. Huggins, J. Electrochem. Soc. 124, 1569 (1977) (the rest-end voltage as the OCV).

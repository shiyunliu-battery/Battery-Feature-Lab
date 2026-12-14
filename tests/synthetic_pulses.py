"""Synthetic cycler files with an exact second-order Thevenin response, for the structure and fit tests."""

from __future__ import annotations

import numpy as np
import polars as pl

TRUTH = {
    "capacity_ah": 2.0,
    "r0": 0.005,
    "r": (0.003, 0.004),
    "tau": (15.0, 150.0),
    "ocv0": 3.0,
    "ocv_slope": 1.2,  # V per unit SOC
}


class Recorder:
    def __init__(self, truth=TRUTH, soc0=0.0):
        self.t = 0.0
        self.soc = soc0
        self.v_rc = np.zeros(2)
        self.truth = truth
        self.rows = []

    def ocv(self, soc):
        return self.truth["ocv0"] + self.truth["ocv_slope"] * soc

    def step(self, duration, current, dt, log=True):
        tr = self.truth
        n = max(round(duration / dt), 1)
        for sample in range(n):
            v = self.ocv(self.soc) + current * tr["r0"] + float(np.sum(self.v_rc))
            if log:
                self.rows.append((self.t, current, v, sample * dt))
            for k in range(2):
                a = np.exp(-dt / tr["tau"][k])
                self.v_rc[k] = self.v_rc[k] * a + current * tr["r"][k] * (1 - a)
            self.soc += current * dt / 3600.0 / tr["capacity_ah"]
            self.t += dt

    def charge_to_full(self, current, dt=10.0):
        while self.soc < 1.0 - 1e-9:
            self.step(dt, current, dt)
            if self.soc >= 1.0:
                break

    def discharge_to_empty(self, current, dt=10.0):
        while self.soc > 1e-9:
            self.step(dt, -current, dt)

    def frame(self, noise_v=0.0, seed=0):
        arr = np.array(self.rows)
        rng = np.random.default_rng(seed)
        v = arr[:, 2] + noise_v * rng.standard_normal(len(arr))
        return pl.DataFrame(
            {
                "test_time_s": arr[:, 0],
                "current_a": arr[:, 1],
                "voltage_v": v,
                "step_time_s": arr[:, 3],
                "_source_row": np.arange(len(arr)),
                "record_index": np.arange(len(arr)),
            }
        )


def hppc_file(pulse_s=10.0, rest_between_s=40.0, soc_levels=9, noise_v=0.0, dt_pulse=0.5):
    """Full charge, full discharge, full charge, then discharge pulses (D, rest, C, rest) at each SOC
    level of a 10 % ladder, with a 1 h rest after each step."""

    rec = Recorder()
    rec.step(600, 0.0, 10.0)
    rec.charge_to_full(1.0)
    rec.step(1800, 0.0, 10.0)
    rec.discharge_to_empty(1.0)
    rec.step(1800, 0.0, 10.0)
    rec.charge_to_full(1.0)
    rec.step(3600, 0.0, 10.0)
    for _ in range(soc_levels):
        rec.step(pulse_s, -4.0, dt_pulse)
        rec.step(rest_between_s, 0.0, 1.0)
        rec.step(pulse_s, 4.0, dt_pulse)
        rec.step(600, 0.0, 5.0)
        rec.step(0.1 * 2.0 / 1.0 * 3600, -1.0, 10.0)  # 10 % of the capacity at 0.5C
        rec.step(3600, 0.0, 10.0)
    return rec.frame(noise_v=noise_v)


def _base(rec, charge_a=1.0):
    rec.step(600, 0.0, 10.0)
    rec.charge_to_full(charge_a)
    rec.step(1800, 0.0, 10.0)
    rec.discharge_to_empty(charge_a)
    rec.step(1800, 0.0, 10.0)
    rec.charge_to_full(charge_a)
    rec.step(3600, 0.0, 10.0)


def pulse_file(durations, current=4.0, rest_s=120.0, dt=0.1):
    """Full charge, discharge, charge, then one discharge pulse per entry of ``durations`` with a
    rest of ``rest_s`` between them: pulses of any length, regular or not."""

    rec = Recorder()
    _base(rec)
    for duration in durations:
        rec.step(duration, -current, dt)
        rec.step(rest_s, 0.0, 1.0)
    return rec.frame()


def chain_file(chains=4, pulse_s=10.0, short_rest_s=20.0, long_rest_s=1500.0, current=4.0, dt=0.5):
    """Chains of a discharge and a charge pulse with only a short rest between them and a long rest
    after each chain: the second pulse of a chain does not start from rest."""

    rec = Recorder()
    _base(rec)
    rec.step(0.3 * 2.0 * 3600, -1.0, 10.0)  # away from the upper voltage, so the charge pulse is accepted
    rec.step(3600, 0.0, 10.0)
    for _ in range(chains):
        rec.step(pulse_s, -current, dt)
        rec.step(short_rest_s, 0.0, 1.0)
        rec.step(pulse_s, current, dt)
        rec.step(long_rest_s, 0.0, 1.0)
    return rec.frame()


def ramped_pulse_file(pulses=3, pulse_s=10.0, rest_s=1500.0, current=4.0, dt=0.5, ramp_fractions=(0.5,)):
    """Discharge pulses whose current rises through ``ramp_fractions`` of the plateau first, as a
    cycler that takes time to reach its set current does: the first sample on the plateau is later."""

    rec = Recorder()
    _base(rec)
    for _ in range(pulses):
        for fraction in ramp_fractions:
            rec.step(dt, -current * fraction, dt)
        rec.step(pulse_s, -current, dt)
        rec.step(rest_s, 0.0, 1.0)
    return rec.frame()


def gitt_file(steps=8, step_hours=0.25, rest_s=1800.0):
    """Full cycle, then regular 0.5C steps of 15 min (12.5 % of the capacity) with long rests."""

    rec = Recorder()
    _base(rec)
    for _ in range(steps):
        rec.step(step_hours * 3600, -1.0, 10.0)
        rec.step(rest_s, 0.0, 10.0)
    return rec.frame()


def low_rate_file():
    """Charge to full at C/20 and discharge to empty at C/20, between rests, twice."""

    rec = Recorder()
    for _ in range(2):
        rec.step(600, 0.0, 10.0)
        rec.charge_to_full(0.1, dt=30.0)
        rec.step(1800, 0.0, 10.0)
        rec.discharge_to_empty(0.1, dt=30.0)
    return rec.frame()


def transition_then_discharge_file(current, transition_a=-0.0026):
    """Full charge, rest, then one sample at a few milliamperes 0.12 s long (a tester passing into the next step,
    logged under a step of its own) and a discharge to empty at ``current``."""

    rec = Recorder()
    ends = []
    for block in (lambda: rec.step(600, 0.0, 10.0), lambda: rec.charge_to_full(1.0), lambda: rec.step(1800, 0.0, 10.0),
                  lambda: rec.step(0.12, transition_a, 0.12), lambda: rec.discharge_to_empty(current, dt=30.0),
                  lambda: rec.step(600, 0.0, 10.0)):
        block()
        ends.append(len(rec.rows))
    steps = np.repeat(np.arange(1, len(ends) + 1), np.diff([0, *ends]))   # the source's step column
    return rec.frame().with_columns(pl.Series("step_index", steps))


def top_pulse_file():
    """Full charge, discharge, charge, then 3 % of the capacity out and a 10 s charge pulse that ends
    at the upper voltage (as an HPPC charge pulse does near 100 %), then a full discharge."""

    rec = Recorder()
    _base(rec)
    rec.step(0.03 * 2.0 * 3600, -1.0, 10.0)
    rec.step(600, 0.0, 10.0)
    rec.step(10, 4.0, 0.5)
    rec.step(600, 0.0, 10.0)
    rec.discharge_to_empty(1.0)
    return rec.frame()


def repeated_full_charge_file(log_use=True):
    """Empty, full charge, 60 % used (not logged when ``log_use`` is false) and charged again (always
    logged), then a full discharge: two full charges in a row with the cell used in between."""

    rec = Recorder(soc0=1.0)
    rec.step(600, 0.0, 10.0)
    rec.discharge_to_empty(1.0)
    rec.step(1800, 0.0, 10.0)
    rec.charge_to_full(1.0)
    rec.step(1800, 0.0, 10.0)
    rec.step(0.6 * 2.0 * 3600, -1.0, 10.0, log=log_use)
    rec.step(600, 0.0, 10.0, log=log_use)
    rec.charge_to_full(1.0)
    rec.step(1800, 0.0, 10.0)
    rec.discharge_to_empty(1.0)
    return rec.frame()


def repeated_step_file(repeats=5):
    """The same 15 min discharge step and rest in each cycle, with a full discharge and charge in
    between: steps of the size of a titration step that are not consecutive."""

    rec = Recorder()
    _base(rec)
    for _ in range(repeats):
        rec.step(900, -1.0, 10.0)
        rec.step(1800, 0.0, 10.0)
        rec.discharge_to_empty(1.0)
        rec.step(1800, 0.0, 10.0)
        rec.charge_to_full(1.0)
        rec.step(1800, 0.0, 10.0)
    return rec.frame()

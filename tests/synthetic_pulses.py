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

    def step(self, duration, current, dt):
        tr = self.truth
        n = max(round(duration / dt), 1)
        for _ in range(n):
            v = self.ocv(self.soc) + current * tr["r0"] + float(np.sum(self.v_rc))
            self.rows.append((self.t, current, v))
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


def pulse_file(durations, current=4.0, rest_s=120.0, dt=0.5):
    """Full charge, discharge, charge, then one discharge pulse per entry of ``durations`` with a
    rest of ``rest_s`` between them: pulses of any length, regular or not."""

    rec = Recorder()
    _base(rec)
    for duration in durations:
        rec.step(duration, -current, dt)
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

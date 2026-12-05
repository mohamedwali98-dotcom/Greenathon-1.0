import numpy as np

from fc.pid import PID


def test_p_only():
    pid = PID(kp=2.0, ki=0.0, kd=0.0, i_limit=1.0)
    assert pid.step(err=1.5, meas=0.0, dt=0.01) == 3.0


def test_no_derivative_kick_on_setpoint_step():
    pid = PID(kp=0.0, ki=0.0, kd=5.0, i_limit=1.0)
    pid.step(err=0.0, meas=1.0, dt=0.01)
    # setpoint jumps (error 0 -> 2) but the measurement is constant: D must stay 0
    assert pid.step(err=2.0, meas=1.0, dt=0.01) == 0.0


def test_derivative_on_measurement_sign():
    pid = PID(kp=0.0, ki=0.0, kd=1.0, i_limit=1.0)
    pid.step(err=0.0, meas=0.0, dt=0.1)
    assert abs(pid.step(err=0.0, meas=0.1, dt=0.1) - (-1.0)) < 1e-9   # rising meas -> negative D


def test_lowpass_reduces_derivative_noise():
    rng = np.random.default_rng(0)
    meas = 0.01 * rng.standard_normal(2000)
    out = {}
    for tau in (0.0, 0.05):
        pid = PID(kp=0.0, ki=0.0, kd=1.0, i_limit=1.0, d_tau=tau)
        out[tau] = np.std([pid.step(0.0, m, 0.005) for m in meas][10:])
    assert out[0.05] < 0.5 * out[0.0]


def test_integral_clamped():
    pid = PID(kp=0.0, ki=1.0, kd=0.0, i_limit=0.5)
    for _ in range(1000):
        pid.step(err=1.0, meas=0.0, dt=0.01)
    assert abs(pid.i) <= 0.5 + 1e-12


def _windup(kb):
    pid = PID(kp=1.0, ki=2.0, kd=0.0, i_limit=100.0, out_min=-1.0, out_max=1.0, kb=kb)
    for _ in range(500):                       # 5 s saturated: error 3, output capped at 1
        pid.step(err=3.0, meas=0.0, dt=0.01)
    i_sat = pid.i
    n = 0
    while pid.step(err=-0.2, meas=0.0, dt=0.01) > 0 and n < 10000:   # error reverses
        n += 1
    return i_sat, n


def test_back_calculation_limits_windup():
    i_plain, n_plain = _windup(kb=0.0)
    i_bc, n_bc = _windup(kb=5.0)
    assert abs(i_bc) < 0.3 * abs(i_plain)
    assert n_bc < n_plain


def test_output_saturated():
    pid = PID(kp=10.0, ki=0.0, kd=0.0, i_limit=1.0, out_min=-2.0, out_max=2.0)
    assert pid.step(err=1.0, meas=0.0, dt=0.01) == 2.0


def test_feedforward_added():
    pid = PID(kp=1.0, ki=0.0, kd=0.0, i_limit=1.0)
    assert pid.step(err=0.5, meas=0.0, dt=0.01, ff=0.25) == 0.75


def test_meas_rate_used_when_given():
    pid = PID(kp=0.0, ki=0.0, kd=2.0, i_limit=1.0)
    assert pid.step(err=0.0, meas=5.0, dt=0.01, meas_rate=0.5) == -1.0


def test_filter_starts_at_first_rate():
    # no start-up transient: the first filtered rate equals the first measured rate
    pid = PID(kp=0.0, ki=0.0, kd=1.0, i_limit=1.0, d_tau=0.1)
    assert pid.step(err=0.0, meas=0.0, dt=0.01, meas_rate=2.0) == -2.0


def test_saturated_step_does_not_preload_opposite_integral():
    # big P error saturates the output: back-calculation must not drive the integral negative
    pid = PID(kp=5.0, ki=0.25, kd=0.0, i_limit=2.0, out_min=-4.0, out_max=4.0, kb=2.0)
    for _ in range(200):
        pid.step(err=2.0, meas=0.0, dt=0.01)
    assert pid.i >= 0.0


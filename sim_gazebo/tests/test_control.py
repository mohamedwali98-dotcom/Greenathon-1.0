import math

import numpy as np

from fc.control import DEFAULT_GAINS, Controller
from fc.vehicle import Vehicle
from fc.wind import Wind, drag_force

VEH = Vehicle.load()
Z3 = np.zeros(3)


def test_vehicle_from_cad():
    assert 0.2 < VEH.mass < 0.3
    assert len(VEH.rotors) == 4
    assert all(abs(math.hypot(x, y) - 0.075) < 1e-3 for x, y, _ in VEH.rotors)
    assert sum(d for _, _, d in VEH.rotors) == 0          # 2 CCW + 2 CW


def test_mixer_reproduces_wrench():
    want = np.array([3.0, 0.01, -0.02, 0.003])
    f = VEH.mix_inv @ want
    assert np.allclose(VEH.mix @ f, want)


def test_hover_equal_rotor_speeds():
    c = Controller(VEH, DEFAULT_GAINS)
    pos = np.array([0, 0, 5.0])
    w, info = c.update(pos, Z3, Z3, Z3, pos, Z3, Z3, 0.0, 0.005)
    assert np.allclose(w, w[0])
    assert abs(4 * VEH.k_f * w[0] ** 2 - VEH.mass * 9.81) < 1e-6


def test_velocity_and_acceleration_feedforward():
    c = Controller(VEH, DEFAULT_GAINS)
    pos, vel, acc = np.array([1.0, 2.0, 5.0]), np.array([1.5, 0.0, 0.0]), np.array([0.3, -0.2, 0.0])
    _, info = c.update(pos, vel, Z3, Z3, pos, vel, acc, 0.0, 0.005)
    # perfect tracking: the commanded acceleration is exactly the path acceleration
    assert np.allclose(info["acc_cmd"][:2], acc[:2], atol=1e-9)


def test_feedforward_can_be_switched_off():
    # common.ff = 0 is the "before" controller: no path accel / velocity feed-forward
    gains = {k: dict(v) for k, v in DEFAULT_GAINS.items()}
    gains["common"]["ff"] = 0.0
    c = Controller(VEH, gains)
    pos, vel, acc = np.array([1.0, 2.0, 5.0]), np.array([0.5, 0.0, 0.0]), np.array([0.3, -0.2, 0.0])
    _, info = c.update(pos, vel, Z3, Z3, pos, vel, acc, 0.0, 0.005)
    # only the D term on the measured velocity remains: -kd * v (below the 4 m/s^2 limit)
    assert np.allclose(info["acc_cmd"][:2], [-DEFAULT_GAINS["position"]["kd"] * 0.5, 0.0], atol=1e-9)


def test_tilt_points_towards_commanded_accel():
    c = Controller(VEH, DEFAULT_GAINS)
    pos = np.array([0, 0, 5.0])
    _, info = c.update(pos, Z3, Z3, Z3, pos + [1.0, 0, 0], Z3, Z3, 0.0, 0.005)
    assert info["pitch_d"] > 0 and abs(info["roll_d"]) < 1e-9       # +x needs nose-down (+pitch)
    _, info = c.update(pos, Z3, Z3, Z3, pos + [0, 1.0, 0], Z3, Z3, 0.0, 0.005)
    assert info["roll_d"] < 0


def test_rotor_speeds_within_limits():
    c = Controller(VEH, DEFAULT_GAINS)
    pos = np.array([0, 0, 0.0])
    w, _ = c.update(pos, Z3, Z3, Z3, pos + [0, 0, 50], Z3, Z3, 0.0, 0.005)
    assert np.all(w >= 0) and np.all(w <= VEH.w_max)


def test_cfd_drag_at_15_ms():
    f = drag_force(np.array([15.0, 0, 0]), VEH.cd * VEH.area)
    assert abs(np.linalg.norm(f) - 0.55) < 0.05 and f[0] > 0


def test_wind_mean_and_gust():
    w = Wind(speed=4.0, dir_deg=90, gust=2.0, gust_period=5.0, turb=0.0)
    vals = np.array([w.at(t) for t in np.arange(0, 50, 0.05)])
    assert np.allclose(vals[:, 0], 0, atol=1e-9)              # blowing towards +y
    assert abs(vals[:, 1].mean() - 4.0) < 0.1 and abs(vals[:, 1].max() - 6.0) < 0.05


def test_wind_turbulence_std():
    w = Wind(speed=5.0, dir_deg=0, gust=0.0, gust_period=5.0, turb=1.0, seed=1)
    vals = np.array([w.at(t)[0] for t in np.arange(0, 600, 0.02)])
    assert abs(vals.std() - 1.0) < 0.25 and abs(vals.mean() - 5.0) < 0.3

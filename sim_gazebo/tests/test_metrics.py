import math

import numpy as np

from fc.vehicle import Vehicle
from tools.mission_metrics import cross_track, rotor_power, step_metrics, survey_area

VEH = Vehicle.load()


def test_cross_track_distance_to_nearest_segment():
    segs = [(np.array([0, 0, 5.0]), np.array([10, 0, 5.0])), (np.array([10, 0, 5.0]), np.array([10, 5, 5.0]))]
    pts = np.array([[5, 1.0], [5, -0.5], [11, 3.0], [-2, 0.0]])
    assert np.allclose(cross_track(pts, segs), [1.0, 0.5, 1.0, 2.0])


def test_step_metrics_second_order():
    zeta, wn = 0.5, 2.0
    t = np.linspace(0, 15, 15001)
    wd = wn * math.sqrt(1 - zeta ** 2)
    y = 2.0 * (1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta / math.sqrt(1 - zeta ** 2) * np.sin(wd * t)))
    over, settle, rise = step_metrics(t, y, 0.0, 2.0)
    assert abs(over - 100 * math.exp(-zeta * math.pi / math.sqrt(1 - zeta ** 2))) < 1.0
    assert abs(settle - 3.0 / (zeta * wn)) < 0.6          # 5 % band ~ 3 / (zeta wn)
    assert 0.5 < rise < 1.2


def test_step_metrics_no_overshoot():
    t = np.linspace(0, 10, 1001)
    over, settle, _ = step_metrics(t, 1 - np.exp(-t), 0.0, 1.0)
    assert over == 0.0 and abs(settle - math.log(20)) < 0.02


def test_rotor_power_matches_momentum_theory_at_hover():
    w = math.sqrt(VEH.mass * 9.81 / 4 / VEH.k_f)
    p = rotor_power(np.full((1, 4), w), VEH, fm=0.6)[0]
    disk = math.pi * VEH.rotor_radius ** 2
    expect = (VEH.mass * 9.81) ** 1.5 / math.sqrt(2 * 1.225 * 4 * disk) / 0.6
    assert abs(p - expect) < 1e-9


def test_survey_area_strip_plus_swath():
    segs = [(np.array([0, 0, 5.0]), np.array([30, 0, 5.0])), (np.array([30, 0, 5.0]), np.array([30, 10, 5.0]))]
    assert abs(survey_area(segs, swath=6.0) - 30 * 16) < 1e-9

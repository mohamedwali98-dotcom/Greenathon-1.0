import dataclasses

import numpy as np

from fc.control import DEFAULT_GAINS, Controller
from fc.mission import Waypoint
from fc.sixdof import SixDof, fly
from fc.vehicle import Vehicle
from fc.wind import Wind

VEH = Vehicle.load()
CALM = Wind(0, 0, 0, 5, 0)


def hover_run(wind, seconds, ref=(0, 0, 5.0), start=(0, 0, 5.0)):
    sim = SixDof(VEH, pos=start)
    ctl = Controller(VEH, DEFAULT_GAINS)
    ref = np.array(ref, float)
    out = []
    for k in range(int(seconds / 0.005)):
        t = k * 0.005
        s = sim.state()
        w, _ = ctl.update(s["pos"], s["vel"], s["rpy"], s["rates"], ref, np.zeros(3), np.zeros(3), 0.0, 0.005)
        sim.run(w, wind.at(t), 0.005)
        out.append(sim.state()["pos"].copy())
    return np.array(out)


def test_hover_holds_altitude():
    p = hover_run(CALM, 10)
    assert np.abs(p[-1000:, 2] - 5).max() < 0.05


def test_step_overshoot_small():
    p = hover_run(CALM, 8, ref=(1, 0, 5))
    assert p[:, 0].max() < 1.2 and abs(p[-1, 0] - 1) < 0.05


def test_gusty_crosswind_position_hold():
    p = hover_run(Wind(5, 90, 2, 4, 0.5, seed=3), 30)
    assert np.abs(p[1000:, 1]).max() < 0.5 and np.abs(p[1000:, 2] - 5).max() < 0.3


def test_free_fall_without_thrust():
    sim = SixDof(dataclasses.replace(VEH, cd=0.0, rotor_drag=0.0), pos=(0, 0, 10))   # gravity only
    for _ in range(200):
        sim.run(np.zeros(4), (0, 0), 0.005)
    assert abs(sim.state()["pos"][2] - (10 - 0.5 * 9.81 * 1.0)) < 0.05


def test_full_mission_flies_and_lands():
    wps = [Waypoint(3, 2, 5, 0, 1.5), Waypoint(9, 2, 5, 0, 1.5)]
    log = fly(VEH, Controller(VEH, DEFAULT_GAINS), wps, CALM, step_x=0.0)
    phases = [r["phase"] for r in log]
    assert phases[-1] == "done"
    surv = [r for r in log if r["phase"] == "survey"]
    assert max(abs(r["y"] - 2) for r in surv) < 0.15
    assert log[-1]["z"] < 0.1


def test_cfd_drag_slows_free_fall():
    sim = SixDof(VEH, pos=(0, 0, 10))
    for _ in range(200):
        sim.run(np.zeros(4), (0, 0), 0.005)
    assert 10 - sim.state()["pos"][2] < 0.5 * 9.81 * 1.0 - 0.02

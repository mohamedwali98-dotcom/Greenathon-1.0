"""Whole flight around a survey CSV: take-off, hold, optional x-step test, transit, survey, return, land."""
from dataclasses import dataclass

import numpy as np

from .mission import Trajectory, Waypoint


@dataclass
class Ref:
    phase: str
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    yaw: float
    done: bool


def _hold(p, yaw):
    p = np.asarray(p, float)
    return lambda t: (p, np.zeros(3), np.zeros(3), yaw)


class FlightPlan:
    def __init__(self, home, wps, step_x=2.0, climb_speed=1.0, land_speed=0.5, hold_s=3.0, step_s=8.0, a_max=0.6):
        if len(wps) < 2:
            raise ValueError("a survey needs at least 2 waypoints")
        hx, hy, hz = home
        z0, yaw0 = wps[0].z, np.radians(wps[0].yaw)
        top = (hx, hy, z0)
        self.phases = []   # (name, duration, f(t_local) -> (pos, vel, acc, yaw))

        def traj(name, start, start_yaw, targets):
            tr = Trajectory(start, start_yaw, targets, a_max)
            self.phases.append((name, tr.duration, tr.sample))
            return tr

        traj("takeoff", home, yaw0, [Waypoint(hx, hy, z0, wps[0].yaw, climb_speed)])
        self.phases.append(("hold", hold_s, _hold(top, yaw0)))
        start = top
        if step_x > 0:
            start = (hx + step_x, hy, z0)
            self.phases.append(("step_x", step_s, _hold(start, yaw0)))
        traj("transit", start, yaw0, [wps[0]])
        survey = traj("survey", (wps[0].x, wps[0].y, wps[0].z), yaw0, wps[1:])
        self.survey_segments = survey.segments
        last = wps[-1]
        traj("return", (last.x, last.y, last.z), np.radians(last.yaw), [Waypoint(hx, hy, last.z, last.yaw, last.speed)])
        traj("land", (hx, hy, last.z), np.radians(last.yaw), [Waypoint(hx, hy, 0.0, last.yaw, land_speed)])
        self.duration = sum(T for _, T, _ in self.phases)
        self.final = (np.array([hx, hy, 0.0]), np.radians(last.yaw))

    def reference(self, t):
        t0 = 0.0
        for name, T, f in self.phases:
            if t < t0 + T:
                p, v, a, yaw = f(t - t0)
                return Ref(name, np.asarray(p, float), np.asarray(v, float), np.asarray(a, float), yaw, False)
            t0 += T
        return Ref("done", self.final[0], np.zeros(3), np.zeros(3), self.final[1], True)

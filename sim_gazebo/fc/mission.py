"""Survey mission: waypoint CSV contract, lawnmower generator, time-parameterised trajectory.

CSV contract (one header row, then one waypoint per row, flown in order):
    x,y,z,yaw,speed
    x, y   metres, local ENU frame (x east, y north), origin = home / take-off point
    z      metres above ground, must be inside the survey band 3..7 m
    yaw    degrees, heading to hold on arrival (0 = facing +x, CCW positive)
    speed  m/s, cruise ground speed on the leg that ENDS at this waypoint, <= 2 m/s
Take-off (vertical climb to the first waypoint's z above home) and return/land are added by the
flight software, not written in the CSV.
"""
import csv
import math
from dataclasses import dataclass

import numpy as np

Z_MIN, Z_MAX, V_MAX = 3.0, 7.0, 2.0
HFOV_DEG = 65.5        # 28 mm lens on a 36 mm sensor (Cam_Drone_Nadir in Cad/3D modeling)
ASPECT = 0.75          # image height / width (4:3)
FIELDS = ["x", "y", "z", "yaw", "speed"]


@dataclass
class Waypoint:
    x: float
    y: float
    z: float
    yaw: float      # deg
    speed: float    # m/s


def write_csv(path, wps):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for p in wps:
            w.writerow([round(p.x, 4), round(p.y, 4), round(p.z, 4), round(p.yaw, 4), round(p.speed, 4)])


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(FIELDS) - set(rows[0]):
        raise ValueError(f"{path}: need header {','.join(FIELDS)} and at least one waypoint")
    return [Waypoint(*(float(r[k]) for k in FIELDS)) for r in rows]


def validate(wps, z_min=Z_MIN, z_max=Z_MAX, v_max=V_MAX):
    for i, p in enumerate(wps):
        if not z_min <= p.z <= z_max:
            raise ValueError(f"waypoint {i}: altitude {p.z} m outside {z_min}..{z_max} m")
        if not 0 < p.speed <= v_max:
            raise ValueError(f"waypoint {i}: speed {p.speed} m/s not in (0, {v_max}] m/s")
    return wps


def footprint(alt, hfov_deg=HFOV_DEG, aspect=ASPECT):
    """Ground footprint (across-track width, along-track height) of the nadir camera [m]."""
    w = 2 * alt * math.tan(math.radians(hfov_deg) / 2)
    return w, aspect * w


def lawnmower(width, length, alt=5.0, speed=1.5, hfov_deg=HFOV_DEG, aspect=ASPECT,
              side_overlap=0.6, origin=(0.0, 0.0), yaw_deg=0.0):
    """Boustrophedon over the strip [0, length] x [0, width]: lanes along x, stepped along y."""
    fw, _ = footprint(alt, hfov_deg, aspect)
    max_spacing = fw * (1 - side_overlap)
    if width <= fw:
        ys = [width / 2]
    else:
        n = math.ceil((width - fw) / max_spacing) + 1
        ys = list(np.linspace(fw / 2, width - fw / 2, n))
    wps = []
    for k, y in enumerate(ys):
        xs = (0.0, length) if k % 2 == 0 else (length, 0.0)
        for x in xs:
            wps.append(Waypoint(origin[0] + x, origin[1] + float(y), alt, yaw_deg, speed))
    return validate(wps)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class _Segment:
    """Straight leg, trapezoidal speed profile, starts and ends at rest."""

    def __init__(self, t0, p0, p1, v, a, yaw0, yaw1):
        self.t0, self.p0, self.p1 = t0, np.asarray(p0, float), np.asarray(p1, float)
        d = self.p1 - self.p0
        self.L = float(np.linalg.norm(d))
        self.u = d / self.L if self.L > 1e-9 else np.zeros(3)
        self.yaw0, self.dyaw = yaw0, _wrap(yaw1 - yaw0)
        self.a = a
        if self.L < 1e-9:
            self.v = 0.0
            self.ta, self.tc = 0.0, 0.0
            self.T = max(abs(self.dyaw) / 0.5, 0.1)    # turn on the spot at <= 0.5 rad/s
            return
        self.v = min(v, math.sqrt(self.L * a))         # triangular if too short to reach v
        self.ta = self.v / a
        self.tc = (self.L - self.v * self.ta) / self.v
        self.T = 2 * self.ta + self.tc

    def sample(self, t):
        t = min(max(t - self.t0, 0.0), self.T)
        if self.L < 1e-9:
            s, sd, sdd, frac = 0.0, 0.0, 0.0, t / self.T
        else:
            if t < self.ta:
                s, sd, sdd = 0.5 * self.a * t * t, self.a * t, self.a
            elif t < self.ta + self.tc:
                s, sd, sdd = 0.5 * self.v * self.ta + self.v * (t - self.ta), self.v, 0.0
            else:
                r = self.T - t
                s, sd, sdd = self.L - 0.5 * self.a * r * r, self.a * r, -self.a
            frac = s / self.L
        yaw = _wrap(self.yaw0 + self.dyaw * frac)
        return self.p0 + s * self.u, sd * self.u, sdd * self.u, yaw


class Trajectory:
    """Reference (pos, vel, acc, yaw) through the waypoints, stopping at each one."""

    def __init__(self, start_xyz, start_yaw, wps, a_max=0.6):
        self.segs, t = [], 0.0
        p, yaw = np.asarray(start_xyz, float), start_yaw
        for w in wps:
            q, yaw1 = np.array([w.x, w.y, w.z], float), math.radians(w.yaw)
            seg = _Segment(t, p, q, w.speed, a_max, yaw, yaw1)
            self.segs.append(seg)
            t += seg.T
            p, yaw = q, yaw1
        self.duration = t
        self.segments = [(s.p0, s.p1) for s in self.segs]

    def index(self, t):
        for i, s in enumerate(self.segs):
            if t < s.t0 + s.T:
                return i
        return len(self.segs) - 1

    def sample(self, t):
        pos, vel, acc, yaw = self.segs[self.index(t)].sample(t)
        if t >= self.duration:      # mission over: hold the last waypoint
            vel, acc = np.zeros(3), np.zeros(3)
        return pos, vel, acc, yaw

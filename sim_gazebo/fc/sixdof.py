"""Standalone 6-DOF rigid-body quad sim (fallback for Gazebo, same controller and log format).

Rigid body + first-order rotor lag, thrust k_f w^2 and yaw torque k_m * thrust per rotor (same as the
gz MulticopterMotorModel), quadratic CFD body drag, linear rotor drag, flat ground at z = 0.
"""
import math

import numpy as np

from .flight import FlightPlan
from .vehicle import G
from .wind import drag_force

LOG_FIELDS = ["t", "phase", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw",
              "rx", "ry", "rz", "rvx", "rvy", "rvz", "ryaw", "w0", "w1", "w2", "w3", "wind_x", "wind_y"]


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_to_rpy(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([roll, pitch, yaw])


class SixDof:
    def __init__(self, veh, pos=(0, 0, 0), yaw=0.0, substep=0.001):
        self.veh, self.h = veh, substep
        self.p = np.array(pos, float)
        self.v = np.zeros(3)
        self.q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        self.om = np.zeros(3)
        self.w = np.zeros(4)

    def state(self):
        return {"pos": self.p.copy(), "vel": self.v.copy(), "rpy": quat_to_rpy(self.q), "rates": self.om.copy(),
                "w": self.w.copy()}

    def run(self, w_cmd, wind_xy, dt):
        veh = self.veh
        wind = np.array([wind_xy[0], wind_xy[1], 0.0])
        for _ in range(max(1, round(dt / self.h))):
            h = self.h
            tau = np.where(w_cmd > self.w, veh.tau_up, veh.tau_down)
            self.w = w_cmd + (self.w - w_cmd) * np.exp(-h / tau)
            f = veh.k_f * self.w ** 2
            wrench = veh.mix @ f                                       # [T, tx, ty, tz] body frame
            R = quat_to_rot(self.q)
            v_rel_body = R.T @ (self.v - wind)
            f_rotor_drag = -veh.rotor_drag * self.w.sum() * np.array([v_rel_body[0], v_rel_body[1], 0.0])
            F = R @ (np.array([0, 0, wrench[0]]) + f_rotor_drag) + drag_force(wind - self.v, veh.cd * veh.area)
            acc = F / veh.mass - np.array([0, 0, G])
            I = veh.inertia
            alpha = (wrench[1:] - np.cross(self.om, I * self.om)) / I
            self.v += acc * h
            self.p += self.v * h
            self.om += alpha * h
            wx, wy, wz = self.om
            qw, qx, qy, qz = self.q
            dq = 0.5 * np.array([-qx * wx - qy * wy - qz * wz, qw * wx + qy * wz - qz * wy,
                                 qw * wy - qx * wz + qz * wx, qw * wz + qx * wy - qy * wx])
            self.q = self.q + dq * h
            self.q /= np.linalg.norm(self.q)
            if self.p[2] <= 0.0:                                       # ground contact: no sinking, no sliding
                self.p[2] = 0.0
                if self.v[2] < 0 or acc[2] <= 0:
                    self.v[:] = 0.0
                    self.om[:] = 0.0
                    _, _, yaw = quat_to_rpy(self.q)
                    self.q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])


def log_row(t, phase, s, ref, w, wind_xy):
    rpy = np.degrees(s["rpy"])
    return {"t": round(t, 3), "phase": phase,
            "x": s["pos"][0], "y": s["pos"][1], "z": s["pos"][2],
            "vx": s["vel"][0], "vy": s["vel"][1], "vz": s["vel"][2],
            "roll": rpy[0], "pitch": rpy[1], "yaw": rpy[2],
            "rx": ref.pos[0], "ry": ref.pos[1], "rz": ref.pos[2],
            "rvx": ref.vel[0], "rvy": ref.vel[1], "rvz": ref.vel[2], "ryaw": math.degrees(ref.yaw),
            "w0": w[0], "w1": w[1], "w2": w[2], "w3": w[3], "wind_x": wind_xy[0], "wind_y": wind_xy[1]}


def fly(veh, ctl, wps, wind, step_x=2.0, home=(0.0, 0.0, 0.0), ctrl_dt=0.005, log_dt=0.02):
    """Fly the whole FlightPlan; returns log rows (dicts with LOG_FIELDS) at 1/log_dt Hz."""
    plan = FlightPlan(home, wps, step_x=step_x)
    sim = SixDof(veh, pos=home, yaw=math.radians(wps[0].yaw))
    log, k, every = [], 0, max(1, round(log_dt / ctrl_dt))
    t_end = plan.duration + 2.0
    while True:
        t = k * ctrl_dt
        s = sim.state()
        ref = plan.reference(t)
        if ref.done:
            w = np.zeros(4)                                            # landed: motors off
        else:
            w, _ = ctl.update(s["pos"], s["vel"], s["rpy"], s["rates"], ref.pos, ref.vel, ref.acc, ref.yaw, ctrl_dt)
        wind_xy = wind.at(t)
        if k % every == 0:
            log.append(log_row(t, ref.phase, s, ref, s["w"], wind_xy))
        if t >= t_end:
            return log
        sim.run(w, wind_xy, ctrl_dt)
        k += 1

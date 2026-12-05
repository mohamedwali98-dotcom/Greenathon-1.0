"""Cascaded PID flight controller (pure Python; flies both Gazebo and the 6-DOF sim).

  path ref (pos, vel, acc, yaw)
    -> position PID (x, y) + feed-forward (path accel + kd * path vel) -> horizontal accel -> tilt
    -> altitude PID (z)    + feed-forward                              -> vertical accel  -> thrust
    -> attitude PID (roll, pitch) + yaw PID -> angular accel x inertia -> torques
    -> mixer from the CAD rotor positions (yaw lowest priority) -> rotor speeds
Every loop: derivative on measurement with a low-pass filter, integral clamping + back-calculation.
Loop gains are in normalised units (accel per error), so they do not depend on mass or inertia.
"""
import math

import numpy as np

from .pid import PID
from .vehicle import G

DEFAULT_GAINS = {
    "altitude": {"kp": 6.0, "ki": 1.5, "kd": 4.5},
    "position": {"kp": 5.0, "ki": 0.25, "kd": 4.5},
    "attitude": {"kp": 72.0, "ki": 2.5, "kd": 11.0},
    "yaw": {"kp": 6.0, "ki": 0.2, "kd": 3.5},
    "common": {"kb": 2.0, "d_tau_pos": 0.05, "d_tau_att": 0.01, "ff": 1.0},  # ff 0 = no feed-forward
}
I_LIMITS = {"altitude": 3.0, "position": 2.0, "attitude": 30.0, "yaw": 10.0}
ACC_Z = (-5.0, 8.0)        # vertical accel command limits [m/s^2]
MAX_HORIZ_ACC = 4.0        # [m/s^2]
MAX_TILT = math.radians(25)
MAX_ALPHA = 400.0          # angular accel command limit [rad/s^2]


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Controller:
    def __init__(self, vehicle, gains):
        self.veh = vehicle
        self.gains = {k: dict(v) for k, v in gains.items()}
        self.reset()

    def reset(self):
        g, c = self.gains, self.gains["common"]

        def mk(loop, lo, hi, tau):
            return PID(g[loop]["kp"], g[loop]["ki"], g[loop]["kd"], I_LIMITS[loop], lo, hi, c["kb"], tau)

        self.pid = {
            "z": mk("altitude", *ACC_Z, c["d_tau_pos"]),
            "x": mk("position", -MAX_HORIZ_ACC, MAX_HORIZ_ACC, c["d_tau_pos"]),
            "y": mk("position", -MAX_HORIZ_ACC, MAX_HORIZ_ACC, c["d_tau_pos"]),
            "roll": mk("attitude", -MAX_ALPHA, MAX_ALPHA, c["d_tau_att"]),
            "pitch": mk("attitude", -MAX_ALPHA, MAX_ALPHA, c["d_tau_att"]),
            "yaw": mk("yaw", -MAX_ALPHA / 4, MAX_ALPHA / 4, c["d_tau_att"]),
        }

    def set_gains(self, gains):
        """Live gain change (tuner window): keep integrator/filter states."""
        for loop, vals in gains.items():
            self.gains.setdefault(loop, {}).update(vals)
        names = {"z": "altitude", "x": "position", "y": "position", "roll": "attitude", "pitch": "attitude", "yaw": "yaw"}
        c = self.gains["common"]
        for k, p in self.pid.items():
            g = self.gains[names[k]]
            p.kp, p.ki, p.kd, p.kb = g["kp"], g["ki"], g["kd"], c["kb"]
            p.d_tau = c["d_tau_att"] if k in ("roll", "pitch", "yaw") else c["d_tau_pos"]

    def update(self, pos, vel, rpy, rates, ref_pos, ref_vel, ref_acc, ref_yaw, dt):
        """World-frame pos/vel, (roll, pitch, yaw) [rad], body rates [rad/s] -> rotor speeds [rad/s]."""
        g, veh, pid = self.gains, self.veh, self.pid
        roll, pitch, yaw = rpy
        kd_p, kd_z, ff = g["position"]["kd"], g["altitude"]["kd"], g["common"].get("ff", 1.0)
        # outer loops; feed-forward = path accel + kd * path vel (the D term acts on the measured velocity)
        ax = pid["x"].step(ref_pos[0] - pos[0], pos[0], dt, vel[0], ff * (ref_acc[0] + kd_p * ref_vel[0]))
        ay = pid["y"].step(ref_pos[1] - pos[1], pos[1], dt, vel[1], ff * (ref_acc[1] + kd_p * ref_vel[1]))
        az = pid["z"].step(ref_pos[2] - pos[2], pos[2], dt, vel[2], ff * (ref_acc[2] + kd_z * ref_vel[2]))
        n = math.hypot(ax, ay)
        if n > MAX_HORIZ_ACC:
            ax, ay = ax * MAX_HORIZ_ACC / n, ay * MAX_HORIZ_ACC / n
        # world accel -> heading frame -> tilt (pitch + => +x, roll + => -y)
        axb = math.cos(yaw) * ax + math.sin(yaw) * ay
        ayb = -math.sin(yaw) * ax + math.cos(yaw) * ay
        pitch_d = clip(math.atan2(axb, G), -MAX_TILT, MAX_TILT)
        roll_d = clip(math.atan2(-ayb, G), -MAX_TILT, MAX_TILT)

        alpha = np.array([
            pid["roll"].step(roll_d - roll, roll, dt, rates[0]),
            pid["pitch"].step(pitch_d - pitch, pitch, dt, rates[1]),
            pid["yaw"].step(wrap(ref_yaw - yaw), yaw, dt, rates[2]),
        ])
        thrust = veh.mass * (G + az) / max(math.cos(roll) * math.cos(pitch), 0.5)
        tau = veh.inertia * alpha
        # yaw has lowest priority: shrink only the yaw part so no rotor saturates
        f_base = veh.mix_inv @ np.array([thrust, tau[0], tau[1], 0.0])
        f_yaw = veh.mix_inv @ np.array([0.0, 0.0, 0.0, tau[2]])
        s = 1.0
        for fb, fy in zip(f_base, f_yaw):
            if fy < 0 and fb + fy < 0:
                s = min(s, max(fb, 0.0) / -fy)
            elif fy > 0 and fb + fy > veh.f_max:
                s = min(s, max(veh.f_max - fb, 0.0) / fy)
        f = np.clip(f_base + s * f_yaw, 0.0, veh.f_max)
        w = np.sqrt(f / veh.k_f)
        return w, {"acc_cmd": np.array([ax, ay, az]), "roll_d": roll_d, "pitch_d": pitch_d, "thrust": thrust}

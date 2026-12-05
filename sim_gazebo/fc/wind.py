"""Wind model (mean + sinusoidal gust + first-order turbulence) and the CFD body drag."""
import math
import random

import numpy as np

RHO = 1.225


def drag_force(v_rel_air, cd_a, rho=RHO):
    """Force on the drone from air moving at v_rel_air relative to it (= wind - drone velocity) [N].

    Quadratic body drag from the OpenFOAM run: Cd = 0.77 on A = 50.7 cm^2 (0.55 N at 15 m/s).
    """
    v = np.asarray(v_rel_air, float)
    return 0.5 * rho * cd_a * np.linalg.norm(v) * v


class Wind:
    """Horizontal wind blowing TOWARDS dir_deg (world frame, 0 = +x)."""

    def __init__(self, speed, dir_deg, gust, gust_period, turb, seed=None, turb_tau=1.5):
        self.speed, self.dir_deg, self.gust, self.gust_period, self.turb = speed, dir_deg, gust, gust_period, turb
        self.tau = turb_tau                      # correlation time of the turbulence [s]
        self.rng = random.Random(seed)
        self.n = [0.0, 0.0]                      # turbulence state (along, across)
        self.t = None

    def at(self, t):
        if self.t is not None and t > self.t and self.turb > 0:
            dt = t - self.t                      # exact discretisation of a first-order Gauss-Markov process
            a = math.exp(-dt / self.tau)
            s = self.turb * math.sqrt(1 - a * a)
            self.n = [a * n + s * self.rng.gauss(0, 1) for n in self.n]
        self.t = t
        gust = self.gust * math.sin(2 * math.pi * t / max(self.gust_period, 0.5))
        along = max(0.0, self.speed + gust + self.n[0])
        d = math.radians(self.dir_deg)
        across = self.n[1] if self.speed > 0 or self.turb > 0 else 0.0
        return (along * math.cos(d) - across * math.sin(d), along * math.sin(d) + across * math.cos(d))

"""PID with derivative on measurement (low-pass filtered), feed-forward and two anti-windup measures.

    u = ff + kp*err + i - kd * d(meas)/dt          (no derivative kick when the setpoint jumps)
    i += dt * ki*err;  i -> 0 by dt*kb*|u_sat - u|   back-calculation: bleeds the integral while saturated
                                                   (towards zero only: a saturated big step must not
                                                   preload the integral with the opposite sign)
    |i| <= i_limit                                 clamping
`i` already includes ki, so changing ki live does not make the output jump.
"""
import math


class PID:
    def __init__(self, kp, ki, kd, i_limit, out_min=-math.inf, out_max=math.inf, kb=0.0, d_tau=0.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit, self.out_min, self.out_max = i_limit, out_min, out_max
        self.kb, self.d_tau = kb, d_tau
        self.reset()

    def reset(self):
        self.i = 0.0
        self.d = 0.0             # filtered measurement rate
        self.prev_meas = None

    def step(self, err, meas, dt, meas_rate=None, ff=0.0):
        first = self.prev_meas is None
        if meas_rate is None:
            meas_rate = 0.0 if first else (meas - self.prev_meas) / dt
        self.prev_meas = meas
        alpha = dt / (self.d_tau + dt) if self.d_tau > 0 and not first else 1.0
        self.d += alpha * (meas_rate - self.d)

        u = ff + self.kp * err + self.i - self.kd * self.d
        u_sat = min(self.out_max, max(self.out_min, u))
        if self.ki > 0:
            self.i += dt * self.ki * err
            bleed = dt * self.kb * (u_sat - u)
            if self.i * bleed < 0:      # back-calculation only bleeds the integral towards zero, never past it
                self.i = self.i + bleed if abs(bleed) < abs(self.i) else 0.0
            self.i = min(self.i_limit, max(-self.i_limit, self.i))
        else:
            self.i = 0.0
        return u_sat

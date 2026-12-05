"""Vehicle parameters of our drone (fc/vehicle.json, written by tools/derive_airframe.py)."""
import json
import os
from dataclasses import dataclass

import numpy as np

JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vehicle.json")
G = 9.81


@dataclass
class Vehicle:
    mass: float
    inertia: np.ndarray        # principal Ixx, Iyy, Izz [kg m^2]
    rotors: list               # (x, y, spin) per rotor; spin +1 = CCW seen from above; index = motor number
    rotor_z: float
    k_f: float                 # thrust = k_f w^2
    k_m: float                 # yaw torque = k_m * thrust
    w_max: float
    rotor_radius: float
    cd: float
    area: float
    tau_up: float
    tau_down: float
    rotor_drag: float          # horizontal rotor drag per rotor = rotor_drag * w * v_rel (gz MulticopterMotorModel)

    @classmethod
    def load(cls, path=JSON):
        with open(path) as f:
            d = json.load(f)
        keys = cls.__dataclass_fields__
        v = cls(**{k: d[k] for k in keys})
        v.inertia = np.array(v.inertia, float)
        return v

    def __post_init__(self):
        r = self.rotors
        # [thrust, tau_x, tau_y, tau_z] = mix @ rotor_forces
        self.mix = np.array([[1.0] * 4, [y for _, y, _ in r], [-x for x, _, _ in r],
                             [-d * self.k_m for _, _, d in r]])
        self.mix_inv = np.linalg.inv(self.mix)
        self.f_max = self.k_f * self.w_max ** 2

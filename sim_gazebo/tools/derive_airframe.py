#!/usr/bin/env python3
"""Derive mass, inertia, rotor positions and the visual mesh of our drone from the Assem2 part STLs.

Run on Windows (needs trimesh):  python sim_gazebo/tools/derive_airframe.py
Writes sim_gazebo/fc/vehicle.json and sim_gazebo/models/greenathon_quad/meshes/quad.stl and prints the
numbers to paste into models/greenathon_quad/model.sdf.

Parts (Cad/3D modeling, mm, CAD is Y-up):
  Part1 body + arms + motor pods + skids, '+' layout, 170 x 170 mm, pods at the 4 arm tips
  Part2 camera housing 16 x 12 x 20      Part3 motor 16 mm can, 19 mm + shaft
  Part4 propeller 91 mm two-blade         Part5 disc 52 x 2.3 mm (assumed: top cover on the hub)
The SOLIDWORKS component transforms (comps.json) are not in the repo, so the parts are placed here by
reading the body geometry: motors sit in the pods (bottom flush with the pod bottom), props on the shafts,
the cover on top of the hub, the camera lens-down under the hub between the skids.
"""
import json
import os

import numpy as np
import trimesh

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
CAD = os.path.join(ROOT, "Cad", "3D modeling")
OUT_JSON = os.path.join(ROOT, "sim_gazebo", "fc", "vehicle.json")
OUT_STL = os.path.join(ROOT, "sim_gazebo", "models", "greenathon_quad", "meshes", "quad.stl")
RHO_CFRP = 1600.0   # kg/m^3, Cad/Choque test/README.md

# ---- assumptions for parts whose STL is only an outline (state them in sim_gazebo/README.md) ----
MOTOR_G = 9.0        # 1404-class brushless motor (16 mm can)
PROP_G = 1.5         # 3.5" polycarbonate two-blade prop
CAMERA_G = 12.0      # small camera module + lens in the 16x12x20 housing
BATTERY_G = 75.0     # 4S 650 mAh LiPo, 60 x 30 x 25 mm, under the hub
AVIONICS_G = 25.0    # FC + 4-in-1 ESC + receiver + GNSS, 30 x 30 x 15 mm on the hub
WIRING_G = 10.0      # wires, screws, straps (lumped with avionics)
W_MAX = 3500.0       # rad/s, loaded top speed of a 1404 motor with a 3.5" prop on 4S
T_MAX = 3.0          # N per rotor at W_MAX (about 300 g thrust per motor)
K_M = 0.010          # rotor yaw torque / thrust [m]
CD, AREA = 0.77, 50.7e-4   # CFD (Cad/Aero dynamic resictance/README.md)


def load(i):
    return trimesh.load(os.path.join(CAD, f"Part{i}.STL"))


def cad_to_gz(m, offset_mm):
    """Translate in CAD mm, then CAD Y-up (x, y, z) -> Gazebo Z-up (x, -z, y), metres, origin on the hub axis."""
    m = m.copy()
    m.apply_translation(offset_mm)
    m.apply_translation([-85.0, 0.0, -85.0])       # body hub axis at CAD x = z = 85
    R = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    m.apply_transform(R)
    m.apply_scale(1e-3)
    return m


def box(size_m, centre_m, mass):
    b = trimesh.creation.box(extents=size_m)
    b.apply_translation(centre_m)
    b.density = mass / b.volume
    return b


def main():
    body, cam, motor, prop, cover = (load(i) for i in range(1, 6))
    pod_bottom, hub_top = 35.32, body.bounds[1][1]          # CAD y of the pod bottoms and the hub top
    pods = [(10.0, 85.0), (160.0, 85.0), (85.0, 10.0), (85.0, 160.0)]   # pod centres (CAD x, z)

    parts = []   # (name, mesh in gz frame, mass kg)
    parts.append(("body", cad_to_gz(body, [0, 0, 0]), body.volume * 1e-9 * RHO_CFRP))
    parts.append(("cover", cad_to_gz(cover, [85 - 26, hub_top, 85 - 26]), cover.volume * 1e-9 * RHO_CFRP))
    motor_top = pod_bottom + 19.0
    for k, (px, pz) in enumerate(pods):
        parts.append((f"motor{k}", cad_to_gz(motor, [px - 8, pod_bottom, pz - 8]), MOTOR_G / 1000))
        parts.append((f"prop{k}", cad_to_gz(prop, [px - 45.5, motor_top, pz - 4.0]), PROP_G / 1000))
    # camera: lens axis is CAD z; turn it lens-down (CAD -y) and hang it under the hub
    c = cam.copy()
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    c.apply_translation(-c.bounds[0])
    ext = c.extents
    parts.append(("camera", cad_to_gz(c, [85 - ext[0] / 2, 6.0, 85 - ext[2] / 2]), CAMERA_G / 1000))

    for name, m, mass in parts:
        m.density = mass / m.volume
    phys = [m for _, m, _ in parts]
    # battery under the arms inside the hub column, avionics stack on top of it (gz frame, metres)
    phys.append(box([0.060, 0.030, 0.025], [0, 0, 0.022], BATTERY_G / 1000))
    phys.append(box([0.030, 0.030, 0.015], [0, 0, 0.042], (AVIONICS_G + WIRING_G) / 1000))

    mass = sum(m.mass for m in phys)
    com = sum(m.mass * m.center_mass for m in phys) / mass
    I = np.zeros((3, 3))
    for m in phys:          # parallel-axis about the overall COM
        d = m.center_mass - com
        I += m.moment_inertia + m.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

    visual = trimesh.util.concatenate([m for _, m, _ in parts])
    os.makedirs(os.path.dirname(OUT_STL), exist_ok=True)
    visual.export(OUT_STL)

    prop_parts = [m for n, m, _ in parts if n.startswith("prop")]
    rotor_xyz = [np.round([m.center_mass[0], m.center_mass[1], m.bounds[0][2]], 4).tolist() for m in prop_parts]
    # spin: front/back (x axis) CCW, left/right (y axis) CW
    spin = [1 if abs(p[0]) > abs(p[1]) else -1 for p in rotor_xyz]
    veh = {
        "mass": round(mass, 4), "com": np.round(com, 4).tolist(),
        "inertia": np.round(np.diag(I), 7).tolist(), "inertia_offdiag": np.round([I[0, 1], I[0, 2], I[1, 2]], 9).tolist(),
        "rotors": [[p[0], p[1], s] for p, s in zip(rotor_xyz, spin)], "rotor_z": rotor_xyz[0][2],
        "k_f": round(T_MAX / W_MAX ** 2, 12), "k_m": K_M, "w_max": W_MAX,
        "rotor_radius": round(prop.extents[0] / 2000, 4), "cd": CD, "area": AREA,
        "tau_up": 0.0125, "tau_down": 0.025, "rotor_drag": 1.0e-5,
        "mass_breakdown_g": {n: round(m.mass * 1000, 1) for n, m, _ in parts} |
                            {"battery": BATTERY_G, "avionics+wiring": AVIONICS_G + WIRING_G},
        "bbox_m": np.round(visual.extents, 4).tolist(),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(veh, f, indent=2)
    print(json.dumps(veh, indent=2))
    hover = np.sqrt(mass * 9.81 / 4 / veh["k_f"])
    print(f"hover {hover:.0f} rad/s per rotor ({hover / W_MAX:.0%} of max), thrust/weight {4 * T_MAX / (mass * 9.81):.1f}")


if __name__ == "__main__":
    main()

# sim_gazebo/

**Owner:** Wali (M3) · task M3.13

Our own survey drone (`Cad/3D modeling/Assem2`) flown in **Gazebo Harmonic** (gz-sim 8, WSL Ubuntu-24.04) by a
cascaded PID, along a **lawnmower survey mission read from a waypoint CSV**, with a **nadir camera** that saves frames,
**wind from our CFD drag** plus gusts and turbulence, and a **metrics script** for the report.
Ported and extended from the CAO 14.0 Matrice 400 sim (`D:/Projects 2026/CAO 14.0/DJI Matrice 400/gazebo_sim`, read-only).

## Run (Wali)

From Windows PowerShell, one line:

```powershell
& "D:\Projects 2026\Greenathone 1.0\sim_gazebo\run.ps1" -Mission
```

Opens Gazebo (camera follows the drone, wind arrows), flies take-off → hold → 2 m step → survey → return → land,
then writes `results/gazebo_mission_log.csv`, `results/gazebo_metrics.csv`, `figures/gazebo_*.png` and the camera
frames in `sim_gazebo/out/frames/` (+ `frames.csv`: sim time and drone pose per frame, for the detector / georeferencing).

| Command | What |
|---|---|
| `run.ps1` | Gazebo + PID tuner window (sliders, setpoint, wind, Arm, Reset, **Fly survey**, Save gains) |
| `run.ps1 -Headless` | same without windows |
| `run.ps1 -Mission [-Headless] [-Wind 4]` | fly the survey once (4 m/s gusty crosswind with `-Wind 4`), then metrics |
| `python sim_gazebo\tools\run_sixdof.py [--wind 4]` | **fallback**: same mission, same controller, standalone 6-DOF sim (no Gazebo) |
| `python sim_gazebo\tools\make_mission.py --width 16 --length 30 --alt 5 --speed 1.5` | regenerate the survey CSV |
| `python sim_gazebo\tools\mission_metrics.py --log a.csv b.csv --label gazebo 6-DOF` | metrics + plots for any logs |
| `wsl -d Ubuntu-24.04 -- python3 tools/autotune.py` (in `sim_gazebo`, stack running) | auto-tune the gains (pattern search, ~30 min) |
| `python -m pytest sim_gazebo/tests -q` | unit tests (pure Python, no Gazebo) |

Regenerate the model/world after a CAD change: `python sim_gazebo\tools\derive_airframe.py` (needs `trimesh`), then
`python sim_gazebo\tools\make_sdf.py`.

## Mission CSV contract

`missions/survey.csv` (the `sim/` planner can write the same file; this folder never imports `sim/`):

```
x,y,z,yaw,speed
2.0,5.2161,5.0,0.0,1.5
32.0,5.2161,5.0,0.0,1.5
...
```

- `x, y`: metres, local ENU (x east, y north), origin = home / take-off point.
- `z`: metres above ground, **3–7 m** (training altitude band); rejected otherwise.
- `yaw`: degrees, heading on arrival (0 = +x, CCW positive), interpolated the short way.
- `speed`: m/s on the leg that ends at this waypoint, **≤ 2 m/s**; rejected otherwise.
- Take-off, the 2 m step test, return and landing are added by the flight software, not written in the CSV.

Fallback generator (`fc/mission.py: lawnmower`): lanes along x, spacing = camera footprint × (1 − side overlap).
Defaults: 5 m altitude, 1.5 m/s, 60 % side overlap → footprint 6.43 × 4.82 m, 5 lanes 2.39 m apart over a
30 × 16 m strip, 160 m of legs. 75 % front overlap needs a frame every ≤ 0.80 s at 1.5 m/s; the camera runs at 2 Hz.

## What is new compared with CAO 14.0

1. **Waypoint survey missions** (`fc/mission.py`, `fc/flight.py`): CSV → trapezoidal (a ≤ 0.6 m/s²) path through the
   waypoints; the controller gets position, velocity and acceleration references.
2. **Nadir camera** in the SDF (`nadir_camera`, 1280 × 960, HFOV 65.5° = 28 mm lens on a 36 mm sensor like the Blender
   scene's `Cam_Drone_Nadir`, 2 Hz) over a beach world with ~80 litter items (bottles, cans, bags, styrofoam,
   flip-flops) and distractors (rocks, driftwood, seaweed) on a tiled procedural sand texture.
3. **Controller upgrades** (`fc/pid.py`, `fc/control.py`, unit-tested without Gazebo):
   integral clamping + back-calculation anti-windup (the back-calculation only bleeds the integral towards zero, so a
   saturated step cannot preload it with the opposite sign: that bug was found by the 6-DOF step test and fixed),
   velocity + acceleration feed-forward from the path, derivative on measurement with a first-order low-pass filter.
4. **Wind from our CFD drag** + sinusoidal gusts + first-order (Gauss–Markov) turbulence (`fc/wind.py`).
5. **Metrics** (`tools/mission_metrics.py`): cross-track RMS/max, altitude band, ground speed, step overshoot /
   settle / rise, rotor power → energy, J/m², battery share.
6. **Same controller in a standalone 6-DOF sim** (`fc/sixdof.py`) as the cut-line fallback and as a cross-check.
7. Tuner window, wind arrows and auto-tune kept and adapted (`controller/`, `tools/autotune.py`).

## Assumptions to check

Airframe (from `tools/derive_airframe.py`, written to `fc/vehicle.json`):

| Item | Value | Source |
|---|---|---|
| Layout | '+' quad, rotors at (±0.075, 0) and (0, ±0.075) m, 0.241 m tip to tip | Part1 body: motor pods at the 4 arm tips |
| Structure | body 67.9 g + 52 mm cover disc 7.2 g | STL volume × CFRP ρ = 1600 kg/m³ (`Cad/Choque test`) |
| Motors | 4 × 9 g (1404 class) | **assumed** (the STL is a 16 mm can outline) |
| Props | 4 × 1.5 g, 91 mm (3.5") | Part4 size; mass **assumed** (polycarbonate) |
| Camera | 12 g | **assumed** |
| Battery | 75 g, 4S 650 mAh, 60 × 30 × 25 mm under the hub | **assumed** |
| Avionics + wiring | 35 g, 30 × 30 × 15 mm on the hub | **assumed** |
| **Total mass** | **239 g**, COM 35 mm above the skids, on the hub axis | sum |
| Inertia | Ixx 2.49e-4, Iyy 2.70e-4, Izz 4.32e-4 kg·m² | trimesh, parallel-axis about the COM |
| Part placement | motors in the pods, props on the shafts, cover on the hub, camera lens-down under the hub | SOLIDWORKS transforms (`comps.json`) are not in the repo |
| Rotors | thrust = 2.45e-7 ω², max 3500 rad/s (3.0 N per rotor), torque/thrust 0.010 m, time constants 12.5 / 25 ms | **assumed** (1404 motor, 3.5" prop, 4S); hover 1547 rad/s = 44 % of max, thrust/weight 5.1 |

Aerodynamics:
- Body drag: Cd 0.77 on A = 50.7 cm² (OpenFOAM, `Cad/Aero dynamic resictance`), 0.55 N at 15 m/s.
  6-DOF sim: quadratic. Gazebo: `WindEffects` is linear, F = k (v_wind − v_drone), so the CFD drag is linearised at
  8 m/s (0.019 N/(m/s)).
- Rotor drag (H-force, not in the CFD run): 1e-5 · Σω · v per rotor set, i.e. 0.062 N/(m/s) at hover, **assumed**
  (typical size for small quads). In Gazebo it is lumped into `WindEffects` (target k = 0.081 N/(m/s));
  `rotorDragCoefficient` in the motor model is 0 so it is not counted twice.
- **Measured** in Gazebo (`results/gazebo_wind_check.csv`, steady hover tilt): k = 0.0835 N/(m/s) at 4 and 8 m/s
  (0.33 / 0.67 N); the 6-DOF model gives 0.29 / 0.65 N.

Energy: induced power from momentum theory, figure of merit 0.6, motor+ESC efficiency 0.75, battery 4S 650 mAh
(34.6 kJ), all **assumed**. Treat the energy numbers as estimates, not measurements.

Simulator lessons kept from CAO 14.0: velocities from consecutive ground-truth poses, no blocking gz service calls in
the control loop (wind arrows/camera follow run in `wind_viz.py`), respawn instead of a gz world reset.

## Results

RESULTS_PLACEHOLDER

## Files

```
fc/            pure-Python flight core: pid, control, mission (CSV + lawnmower + trajectory), flight (phases),
               wind (CFD drag, gusts, turbulence), sixdof (fallback sim), vehicle (+ vehicle.json)
controller/    pid_tuner.py (Gazebo bridge + HTTP API :8765), tuner_window.py, wind_viz.py, gains.json (Save gains)
models/        greenathon_quad (generated SDF + CAD mesh), beach_sand (texture + tiled quad)
worlds/        beach_survey.sdf (generated)
missions/      survey.csv
tools/         derive_airframe, make_sdf, make_mission, run_mission, run_sixdof, mission_metrics, autotune
tests/         pytest, no Gazebo needed
out/           camera frames + video (not committed)
```

# Gazebo PID survey-flight sim of our drone (M3.13) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fly our own Assem2 quad in Gazebo Harmonic (WSL) along a lawnmower survey mission with a cascaded PID (anti-windup, feed-forward, filtered D), a nadir camera that saves frames, CFD-based wind, and a metrics script that writes `results/gazebo_metrics.csv` + `figures/gazebo_*.png`.

**Architecture:** All flight logic lives in a pure-Python package `sim_gazebo/fc/` (no `gz` import): PID, cascaded controller, mission CSV + lawnmower generator + trajectory, wind model, and a standalone 6-DOF sim. The Gazebo bridge `controller/pid_tuner.py` (ported from CAO 14.0) only converts odometry → `fc` → rotor speeds and serves the same HTTP API on :8765 (+ `/api/mission`). The same `fc.Controller` flies both Gazebo and the 6-DOF fallback, so the cut line costs nothing.

**Tech Stack:** Python 3 + numpy (WSL Ubuntu-24.04 and Windows), pytest, trimesh (Windows, airframe derivation), matplotlib, Gazebo Harmonic gz-sim 8.15 + gz-transport13 Python bindings, ffmpeg (Windows) for the video.

**Spec:** `docs/tasks/M3_WALI.md` task M3.13 + the session brief (CAO 14.0 reference at `D:/Projects 2026/CAO 14.0/DJI Matrice 400/gazebo_sim/`, read-only).

## Global Constraints

- Edit only `sim_gazebo/` and this plan; outside them create only `results/gazebo_*.csv` and `figures/gazebo_*.png`.
- Never modify `Cad/` or anything under `D:/Projects 2026/CAO 14.0/` (copy what is needed).
- Survey limits: altitude 3–7 m AGL, ground speed ≤ 2 m/s; side overlap ≥ 60 %, front overlap ≥ 75 % (WINNING_PLAN §sim).
- Nadir camera: 28 mm on 36 mm sensor (Blender scene `Cam_Drone_Nadir`) → HFOV 65.5°.
- Drag: Cd ≈ 0.77, A = 50.7 cm², ρ = 1.225 → ≈ 0.55 N at 15 m/s.
- CFRP ρ = 1600 kg/m³ for all printed/structural parts.
- No blocking gz service calls in the control loop; no gz world reset with the GUI open (respawn instead).
- Commits as the repo-local identity, no Claude co-author/"Generated with" lines; no push, no merge.

## Review Focus

1. Saturated rotors during a takeoff climb → integrators must not wind up (back-calc test in Task 1).
2. Setpoint jumps at waypoint switches → no derivative kick (derivative on measurement test, Task 1).
3. Noisy finite-difference velocities from Gazebo poses → filtered D must reduce noise (Task 1).
4. A mission CSV outside 3–7 m or > 2 m/s → reject with a clear error (Task 2).
5. Yaw wrap at ±180° in waypoints → shortest-way interpolation (Task 2).

---

### Task 1: PID with anti-windup, filtered derivative-on-measurement, feed-forward

**Files:** Create `sim_gazebo/fc/__init__.py`, `sim_gazebo/fc/pid.py`; Test `sim_gazebo/tests/test_pid.py`

**Interfaces — Produces:** `PID(kp, ki, kd, i_limit, out_min=-inf, out_max=inf, kb=0.0, d_tau=0.0)`; `PID.step(err, meas, dt, meas_rate=None, ff=0.0) -> float`; `PID.reset()`; attribute `PID.i` (integral contribution, already × ki).

- [ ] Tests: `test_p_only`, `test_no_derivative_kick_on_setpoint_step` (setpoint jump with constant measurement → D term 0), `test_lowpass_reduces_derivative_noise` (std of output with `d_tau=0.05` < 0.5 × unfiltered), `test_integral_clamped` (|i| ≤ i_limit), `test_back_calculation_limits_windup` (saturated for 5 s: |i| with kb=5 < 0.3 × |i| with kb=0, and recovers sign faster), `test_feedforward_added`.
- [ ] Implement: `i += dt*(ki*err + kb*(u_sat - u))`, clamp ±i_limit; also clamp-freeze when saturated in the error direction (conditional integration); D from `meas_rate` if given else Δmeas/dt, then first-order LPF `alpha = dt/(d_tau+dt)`.
- [ ] Run `python -m pytest sim_gazebo/tests/test_pid.py -v` → PASS. Commit.

### Task 2: Mission CSV contract, lawnmower generator, trajectory

**Files:** Create `sim_gazebo/fc/mission.py`, `sim_gazebo/tools/make_mission.py`; Test `sim_gazebo/tests/test_mission.py`

**Interfaces — Produces:** `Waypoint(x, y, z, yaw_deg, speed)`; `read_csv(path) -> list[Waypoint]` / `write_csv(path, wps)` (header `x,y,z,yaw,speed`; ENU metres from home, z AGL, yaw deg, speed m/s to reach that waypoint); `validate(wps, z_min=3, z_max=7, v_max=2)` raises `ValueError`; `footprint(alt, hfov_deg, aspect) -> (w, h)`; `lawnmower(width, length, alt=5.0, speed=1.5, hfov_deg=65.5, aspect=0.75, side_overlap=0.6, origin=(0,0), yaw_deg=0) -> list[Waypoint]`; `Trajectory(start_xyz, start_yaw, wps, a_max=0.6)` with `.duration`, `.sample(t) -> (pos[3], vel[3], acc[3], yaw_rad)`, `.segments` (list of (p0, p1)) — trapezoidal speed per segment, stop at each waypoint, yaw shortest-way.

- [ ] Tests: CSV round-trip; validate rejects z=8 and speed=2.5; lane spacing == footprint_w × (1−overlap); lanes cover the width; trajectory starts/ends at rest at endpoints, |v| ≤ segment speed + 1e-6, |a| ≤ a_max + 1e-6; yaw 170°→−170° moves through 180°.
- [ ] Implement; `make_mission.py --width 20 --length 30 --alt 5 --speed 1.5 --out sim_gazebo/missions/survey.csv` (default mission). Commit.

### Task 3: Vehicle params from CAD + cascaded controller + wind + 6-DOF sim

**Files:** Create `sim_gazebo/tools/derive_airframe.py` (Windows, trimesh) → `sim_gazebo/fc/vehicle.json`, `sim_gazebo/models/greenathon_quad/meshes/quad.stl`, and printed SDF numbers; `sim_gazebo/fc/vehicle.py`, `sim_gazebo/fc/control.py`, `sim_gazebo/fc/wind.py`, `sim_gazebo/fc/sixdof.py`; Tests `sim_gazebo/tests/test_control.py`, `test_sixdof.py`.

**Interfaces — Produces:** `Vehicle.load()` fields `mass, inertia[3], rotors[(x,y,dir)], k_f, k_m, w_max, rotor_radius, cd_a, tau_up, tau_down`; `vehicle.mix_inv`; `Controller(vehicle, gains).update(pos, vel, rpy, rates, ref_pos, ref_vel, ref_acc, ref_yaw, dt) -> (w[4], info)`; `Controller.reset()`; `DEFAULT_GAINS` dict loops `altitude, position, attitude, yaw` with `kp, ki, kd` (+ shared `kb`, `d_tau`); `Wind(speed, dir_deg, gust, gust_period, turb, seed).at(t) -> (wx, wy)` (mean + sinusoidal gust + first-order (Dryden-like) turbulence); `drag_force(v_rel, cd_a, rho=1.225)`; `SixDof(vehicle).step(w_cmd, wind_xy, dt)`; `simulate(controller, trajectory, wind, t_end, dt=0.002) -> log rows` (same columns as the Gazebo log).

- [ ] Tests: hover: rotor speeds equal & thrust = m g at zero error; mixer reproduces requested [T, τ]; with pos error 0 and vel = ref_vel the horizontal accel cmd == ref_acc (feed-forward); 6-DOF closed loop: hover 10 s at 5 m holds |z−5| < 0.05; 1 m x-step overshoot < 20 %; 3 m/s crosswind with gusts keeps |y| < 0.5 m; drag at 15 m/s ≈ 0.55 N ± 0.05.
- [ ] Commit.

### Task 4: Gazebo model, world (beach + litter + nadir camera), bridge, tools

**Files:** `sim_gazebo/models/greenathon_quad/{model.sdf,model.config}`, `sim_gazebo/tools/make_world.py` → `sim_gazebo/worlds/beach_survey.sdf`, `sim_gazebo/controller/{pid_tuner.py,tuner_window.py,wind_viz.py}`, `sim_gazebo/tools/{run_mission.py,step_test.py,autotune.py}`, `sim_gazebo/{run.sh,run.ps1,env.sh}`.

- [ ] Port CAO 14.0 bridge onto `fc.Controller`; add `/api/mission` (load CSV, fly takeoff → waypoints → home → land, write `results/gazebo_mission_log.csv`), `phase` column, and a pre-mission x-step.
- [ ] Camera: `<sensor type="camera">` pointing −Z, HFOV 1.143 rad, 1280×960, 2 Hz, `<save enabled="true">` to `sim_gazebo/out/frames/`; world loads `gz-sim-sensors-system` (ogre2).
- [ ] Verify: `run.ps1 -Headless -Mission` flies the mission; log + frames exist. Commit.

### Task 5: Metrics, plots, README, video

**Files:** `sim_gazebo/tools/mission_metrics.py`; Test `sim_gazebo/tests/test_metrics.py`; `sim_gazebo/README.md`.

**Interfaces — Produces:** `cross_track(points, segments) -> np.ndarray`; `step_metrics(t, y, y0, y1) -> (overshoot_pct, settle_s)`; `rotor_power(w, vehicle, fm=0.6) -> W`; `main(log_csv, mission_csv, out_csv, fig_prefix)`.

- [ ] Tests: cross-track of a point 1 m off a segment == 1; step metrics on a synthetic 2nd-order response match analytic overshoot ±1 %; hover power within the momentum-theory value.
- [ ] Run on the Gazebo log (and the 6-DOF log as comparison) → `results/gazebo_metrics.csv`, `figures/gazebo_path.png`, `gazebo_altitude.png`, `gazebo_speed.png`, `gazebo_crosstrack.png`; frames → `sim_gazebo/out/survey.mp4` (ffmpeg). README: run, assumptions, results. Commit.

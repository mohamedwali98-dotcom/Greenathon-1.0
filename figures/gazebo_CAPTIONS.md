# Gazebo flight sim (M3.13): figure captions

All images come from real runs on 2026-12-06 in Gazebo Harmonic 8 (WSL Ubuntu-24.04): our drone from the `Cad/`
STLs flying over **Plage de Rejiche (Mahdia)**, the world exported from Ayoub's Blender scene
`Cad/blender_rejiche_beach/rejiche_beach_sim.blend` by `sim_gazebo/tools/export_rejiche.py` (RGB colours baked to
textures; 240 litter pieces of the 7 TUN-MED-MAR-UAV-LITTER classes). Commands run from the repo root; `wsl:` lines
run inside WSL from `sim_gazebo/`. Lines marked **6-DOF fallback** are from the standalone Python simulator
`sim_gazebo/fc/sixdof.py`, not Gazebo (it has no world, so it does not depend on the beach scene).

World: `D:\blender\blender.exe -b Cad\blender_rejiche_beach\rejiche_beach_sim.blend --python sim_gazebo\tools\export_rejiche.py`, then `python sim_gazebo\tools\make_sdf.py`.

Flight logs used below (each one full survey: take-off, hold, 2 m step, 5 lanes × 30 m at 5 m / 1.5 m/s, land):
- `results/gazebo_mission_log.csv` ← `wsl: bash run.sh --mission --headless --wind 0` (also writes the nadir frames to `sim_gazebo/out/frames/`)
- `results/gazebo_mission_log_wind4.csv` ← `wsl: bash run.sh --mission --headless --wind 4 --log "$PWD/../results/gazebo_mission_log_wind4.csv" --frames-out out/frames_wind4` (also chase frames in `out/frames_wind4_chase/`)
- `results/gazebo_mission_log_before.csv` / `_before_wind4.csv` ← the same with `--wind 0` / `--wind 4` plus `--gains '{"common": {"ff": 0, "kb": 0, "d_tau_pos": 0, "d_tau_att": 0}}' --log "$PWD/../results/gazebo_mission_log_before[_wind4].csv"`
- **6-DOF fallback** `results/gazebo_sixdof_log.csv` / `_wind4.csv` ← `python sim_gazebo\tools\run_sixdof.py` / `python sim_gazebo\tools\run_sixdof.py --wind 4 --out results/gazebo_sixdof_log_wind4.csv`

| Image | Caption | Command |
|---|---|---|
| `gazebo_gui_hover.png` | Gazebo window: our quad hovering 5 m above the take-off point on Rejiche Beach in 4 m/s wind towards +y (±1.6 m/s gust, 0.6 m/s turbulence); the arrows are the live wind (they drift with the air, colour green → red with speed); litter, limestone stones, dune scrub, palms and the Mahdia villas inland. | `wsl: bash run.sh` (GUI), then `wsl: python3 tools/gui_screenshots.py` |
| `gazebo_tuner_window.png` | PID tuner window (Tk + matplotlib, live): gains for the altitude / position / attitude / yaw loops, setpoint and wind controls, and the last 20 s of altitude, position, roll/pitch vs command, yaw, rotor speeds and wind while hovering in the 4 m/s gusty wind. | same `gui_screenshots.py` run |
| `gazebo_gui_survey.png`, `gazebo_gui_survey2.png` | Gazebo window during the lawnmower survey (5 m, 1.5 m/s) over the Rejiche litter field in the same 4 m/s gusty crosswind, camera following the drone, wind arrows visible; 20 s and 60 s into the survey phase. | same `gui_screenshots.py` run |
| `gazebo_path.png` | Planned vs flown survey path, top view, with the nadir camera swath (60 % side overlap): Gazebo calm and wind4, and **6-DOF fallback** calm and wind4. | `python sim_gazebo\tools\mission_metrics.py --log results/gazebo_mission_log.csv results/gazebo_mission_log_wind4.csv results/gazebo_sixdof_log.csv results/gazebo_sixdof_log_wind4.csv --label gazebo gazebo-wind4 6-DOF 6-DOF-wind4` |
| `gazebo_altitude.png` | Altitude (above the take-off point) vs time with the 3–7 m survey band shaded; Gazebo calm / wind4 and **6-DOF fallback** calm / wind4. The sand under the strip is 0–0.9 m higher than at take-off, so the height above the sand is 4.1–5.0 m. | same `mission_metrics.py` command |
| `gazebo_speed.png` | Ground speed (0.2 s moving average) vs time with the 2 m/s limit; the spike near 10 s is the deliberate raw 2 m step test, outside the survey. Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_crosstrack.png` | Cross-track error to the planned legs during the survey; Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_step.png` | 2 m x-step at 5 m altitude with our PID; Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_power.png` | Induced rotor power (momentum theory, FM 0.6, assumed) vs time; Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_pid_step_before_after.png` | 2 m x-step in Gazebo, before (our PID with the upgrades switched off: no feed-forward, no back-calculation anti-windup, unfiltered derivative; integral clamp kept) vs after (our PID), calm and 4 m/s gusty wind, with overshoot and 5 % settle time. | `python sim_gazebo\tools\report_figures.py` |
| `gazebo_pid_tracking_before_after.png` | Distance to the moving path reference during the survey in Gazebo, before vs after the PID upgrades (without feed-forward the D term on the measured velocity holds the drone about 1 m behind the moving reference), calm and 4 m/s gusty wind. | `python sim_gazebo\tools\report_figures.py` |
| `gazebo_wind_profile.png` | Wind speed applied in Gazebo during the wind4 survey: 4 m/s mean, ±1.6 m/s sinusoidal gust (5 s period), Gauss–Markov turbulence σ 0.6 m/s. | `python sim_gazebo\tools\report_figures.py` |
| `gazebo_nadir_frames.png` | Three nadir camera frames (1280×960, HFOV 65.5°, 2 Hz) at 5 m during the calm Gazebo survey over Rejiche Beach, with the drone's pose; the small cross is the drone's shadow. | calm run above, then `python sim_gazebo\tools\report_figures.py` |
| `gazebo_nadir_frame.png` | One full-size nadir camera frame from the calm Gazebo survey (the middle frame at survey altitude). | calm run above, then `python sim_gazebo\tools\report_figures.py` |
| `gazebo_chase_view.png` | Chase camera on our drone (sensor 0.75 m behind/left and 0.5 m above) during the wind4 survey over Rejiche Beach; the same frames make `sim_gazebo/media/survey_pitch.mp4`. | wind4 run above, then `python sim_gazebo\tools\report_figures.py` (video: `.\sim_gazebo\tools\make_video.ps1 -Frames sim_gazebo\out\frames_wind4 -Out sim_gazebo\media\survey_pitch.mp4 -Title "Greenathon survey quad over Rejiche Beach (Mahdia) - Gazebo, 4 m/s gusty wind - 4x speed"`) |

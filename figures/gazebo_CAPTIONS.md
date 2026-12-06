# Gazebo flight sim (M3.13): figure captions

All images come from real runs on 2026-12-05 (Gazebo Harmonic 8 in WSL Ubuntu-24.04, our drone from the
`Cad/` STLs). Commands run from the repo root; `wsl` lines run inside WSL from `sim_gazebo/`. Lines marked
**6-DOF fallback** are from the standalone Python simulator `sim_gazebo/fc/sixdof.py`, not Gazebo.

Flight logs used below:
`results/gazebo_mission_log.csv` ← `.\sim_gazebo\run.ps1 -Mission -Headless`;
`results/gazebo_mission_log_wind4.csv` ← `wsl: bash run.sh --mission --headless --wind 4 --log "$PWD/../results/gazebo_mission_log_wind4.csv"`;
`results/gazebo_mission_log_before.csv` / `_before_wind4.csv` ← the same with `--wind 0` / `--wind 4` plus
`--gains '{"common": {"ff": 0, "kb": 0, "d_tau_pos": 0, "d_tau_att": 0}}' --log "$PWD/../results/gazebo_mission_log_before[_wind4].csv"`;
**6-DOF fallback** `results/gazebo_sixdof_log.csv` / `_wind4.csv` ← `python sim_gazebo\tools\run_sixdof.py` / `--wind 4 --out results/gazebo_sixdof_log_wind4.csv`.

| Image | Caption | Command |
|---|---|---|
| `gazebo_gui_hover.png` | Gazebo window: our quad hovering at 5 m over the beach litter field in 4 m/s wind towards +y (1.6 m/s gust, 0.6 m/s turbulence); the arrows are the live wind (drift with the air, colour green → red with speed). | `wsl: bash run.sh` (GUI), wind set to 4 m/s via `POST /api/wind`, armed at z 5 m, then `wsl: python3 tools/grab_window.py "Gazebo Sim" ../figures/gazebo_gui_hover.png --size 1600x900` |
| `gazebo_gui_survey.png`, `gazebo_gui_survey2.png` | Gazebo window during the lawnmower survey (5 m, 1.5 m/s) in the same 4 m/s gusty crosswind, camera following the drone, wind arrows visible; 20 s and 60 s into the survey phase. | `wsl: bash run.sh`, wind as above, `POST /api/mission {"csv": "missions/survey.csv"}`, then `wsl: python3 tools/grab_window.py "Gazebo Sim" ../figures/gazebo_gui_survey.png` at survey + 20 s / + 60 s |
| `gazebo_tuner_window.png` | PID tuner window (Tk + matplotlib, live): gains for the altitude / position / attitude / yaw loops, setpoint and wind controls, and the last 20 s of altitude, position, roll/pitch vs command, yaw, rotor speeds and wind while hovering in the 4 m/s gusty wind. | `wsl: bash run.sh` (GUI) with the hover above, then `wsl: python3 tools/grab_window.py "PID Tuner" ../figures/gazebo_tuner_window.png` |
| `gazebo_path.png` | Planned vs flown survey path, top view, with the nadir camera swath (60 % side overlap): Gazebo calm and wind4, and **6-DOF fallback** calm and wind4. | `python sim_gazebo\tools\mission_metrics.py --log results/gazebo_mission_log.csv results/gazebo_mission_log_wind4.csv results/gazebo_sixdof_log.csv results/gazebo_sixdof_log_wind4.csv --label gazebo gazebo-wind4 6-DOF 6-DOF-wind4` |
| `gazebo_altitude.png` | Altitude vs time with the 3–7 m survey band shaded; Gazebo calm / wind4 and **6-DOF fallback** calm / wind4. | same `mission_metrics.py` command |
| `gazebo_speed.png` | Ground speed (0.2 s moving average) vs time with the 2 m/s limit; the 2.1 m/s spike near 10 s is the deliberate raw 2 m step test, outside the survey. Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_crosstrack.png` | Cross-track error to the planned legs during the survey; Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_step.png` | 2 m x-step at 5 m altitude with our PID; Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_power.png` | Induced rotor power (momentum theory, FM 0.6, assumed) vs time; Gazebo and **6-DOF fallback** runs. | same `mission_metrics.py` command |
| `gazebo_pid_step_before_after.png` | 2 m x-step in Gazebo, before (our PID with the upgrades switched off: no feed-forward, no back-calculation anti-windup, unfiltered derivative; integral clamp kept) vs after (our PID), calm and 4 m/s gusty wind, with overshoot and 5 % settle time. | `python sim_gazebo\tools\report_figures.py` |
| `gazebo_pid_tracking_before_after.png` | Distance to the moving path reference during the survey in Gazebo, before vs after the PID upgrades (feed-forward removes the lag behind the moving reference), calm and 4 m/s gusty wind. | `python sim_gazebo\tools\report_figures.py` |
| `gazebo_wind_profile.png` | Wind speed applied in Gazebo during the wind4 survey: 4 m/s mean, ±1.6 m/s sinusoidal gust (5 s), Gauss–Markov turbulence σ 0.6 m/s (max 7.3 m/s). | `python sim_gazebo\tools\report_figures.py` |
| `gazebo_nadir_frames.png` | Three nadir camera frames (1280×960, HFOV 65.5°, 2 Hz) at 5 m over the litter field during the calm Gazebo survey, with the drone's pose; the small cross is the drone's shadow. | `.\sim_gazebo\run.ps1 -Mission -Headless` (writes `sim_gazebo/out/frames/`), then `python sim_gazebo\tools\report_figures.py` |
| `gazebo_nadir_frame.png` | One full-size nadir camera frame from the calm Gazebo survey. | `.\sim_gazebo\run.ps1 -Mission -Headless`, then copy `sim_gazebo/out/frames/frame_0120.jpg` to PNG (PIL) |
| `gazebo_chase_view.png` | Chase camera on our drone (sensor attached 0.75 m behind/left and 0.5 m above), survey in 3 m/s gusty wind; the same frames make `sim_gazebo/media/survey_pitch.mp4`. | `wsl: bash run.sh --mission --headless --wind 3 --log /tmp/pitch_mission_log.csv --frames-out out/pitch`, then copy `sim_gazebo/out/pitch_chase/chase_00600.jpg` to PNG (PIL) |

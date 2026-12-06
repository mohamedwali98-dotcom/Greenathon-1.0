#!/usr/bin/env python3
"""Report figures from real Gazebo runs (logs in results/, nadir frames in sim_gazebo/out/frames):

    python sim_gazebo/tools/report_figures.py
writes figures/gazebo_{pid_step_before_after, pid_tracking_before_after, wind_profile, nadir_frames, nadir_frame,
chase_view}.png.

"before" = the PID upgrades switched off (no feed-forward, no back-calculation anti-windup, unfiltered derivative;
the integral clamp stays), flown with run_mission.py --gains (see figures/gazebo_CAPTIONS.md);
"after" = the default gains of fc/control.py. Same mission, same world, same wind settings.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..")
ROOT = os.path.join(SIM, "..")
sys.path.insert(0, SIM)
sys.path.insert(0, HERE)
from mission_metrics import BAND_COLOR, INK, REF_COLOR, read_log, step_metrics  # noqa: E402

AFTER, BEFORE = "#257de0", "#f47230"          # fixed slots: after = our PID, before = upgrades off
RES = os.path.join(ROOT, "results")
WIND4 = dict(speed=4.0, gust=1.6)   # run_mission.py --wind 4


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "legend.frameon": False})
    return plt


def save(plt, fig, fig_dir, name):
    fig.tight_layout()
    path = os.path.join(fig_dir, f"gazebo_{name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("->", os.path.relpath(path, ROOT))


def pairs():
    """(title, before log, after log) for the conditions that have both logs."""
    out = []
    for cond, suffix in (("calm", ""), ("4 m/s gusty crosswind", "_wind4")):
        b = os.path.join(RES, f"gazebo_mission_log_before{suffix}.csv")
        a = os.path.join(RES, f"gazebo_mission_log{suffix}.csv")
        if os.path.exists(a) and os.path.exists(b):
            out.append((cond, read_log(b), read_log(a)))
    return out


def step_fig(plt, fig_dir):
    runs = pairs()
    if not runs:
        print("no before/after logs: skip step + tracking figures")
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.8), squeeze=False, sharey=True)
    for ax, (cond, b, a) in zip(axes[0], runs):
        for label, log, col in (("before: upgrades off (no FF, no back-calc., raw D)", b, BEFORE), ("after: anti-windup + FF + D filter", a, AFTER)):
            m = log["phase"] == "step_x"
            i0 = np.nonzero(m)[0][0]
            x0, x1 = log["x"][i0 - 1], log["rx"][m][0]
            t = log["t"][m] - log["t"][m][0]
            over, settle, _ = step_metrics(log["t"][m], log["x"][m], x0, x1)
            st = f"settle {settle:.1f} s" if np.isfinite(settle) else f"not settled in {t[-1]:.0f} s"
            ax.plot(t, log["x"][m] - x0, color=col, lw=2, label=f"{label}\n  overshoot {over:.1f} %, {st}")
        ax.axhline(x1 - x0, ls="--", color=REF_COLOR, lw=1.3)
        ax.axhspan((x1 - x0) * 0.95, (x1 - x0) * 1.05, color=BAND_COLOR, lw=0)
        ax.set_title(f"2 m x-step at 5 m altitude, {cond}", loc="left")
        ax.set_xlabel("time since step [s]")
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0][0].set_ylabel("x displacement [m] (band: ±5 %)")
    save(plt, fig, fig_dir, "pid_step_before_after")

    fig, axes = plt.subplots(len(runs), 1, figsize=(8.5, 3.0 * len(runs)), squeeze=False, sharex=True)
    for ax, (cond, b, a) in zip(axes[:, 0], runs):
        for label, log, col in (("before: upgrades off", b, BEFORE), ("after: our PID", a, AFTER)):
            m = log["phase"] == "survey"
            e = np.hypot(log["x"][m] - log["rx"][m], log["y"][m] - log["ry"][m]) * 100
            t = log["t"][m] - log["t"][m][0]
            ax.plot(t, e, color=col, lw=1.4, label=f"{label} (RMS {np.sqrt(np.mean(e ** 2)):.1f} cm, max {e.max():.1f} cm)")
        ax.set_title(f"Distance to the moving path reference during the survey, {cond}", loc="left")
        ax.set_ylabel("tracking error [cm]")
        ax.legend(loc="upper right", fontsize=8.5)
    axes[-1, 0].set_xlabel("time since survey start [s]")
    save(plt, fig, fig_dir, "pid_tracking_before_after")


def wind_fig(plt, fig_dir):
    path = os.path.join(RES, "gazebo_mission_log_wind4.csv")
    log = read_log(path)
    t, w = log["t"], np.hypot(log["wind_x"], log["wind_y"])
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.axhspan(WIND4["speed"] - WIND4["gust"], WIND4["speed"] + WIND4["gust"], color=BAND_COLOR, lw=0,
               label="sinusoidal gust range ±1.6 m/s (5 s period)")
    ax.axhline(WIND4["speed"], color=REF_COLOR, ls="--", lw=1.3, label="mean 4 m/s")
    ax.plot(t, w, color="#257de0", lw=1.0, label=f"applied in Gazebo (+ turbulence σ 0.6 m/s), max {w.max():.1f} m/s")
    ax.set_xlabel("mission time [s]")
    ax.set_ylabel("wind speed [m/s]")
    ax.set_ylim(0, max(8.0, w.max() + 0.5))
    ax.set_title("Wind during the wind4 survey (blowing towards +y, across the lanes)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3, fontsize=8.5)
    save(plt, fig, fig_dir, "wind_profile")


def nadir_fig(plt, fig_dir, frames_dir, n=3):
    idx = os.path.join(frames_dir, "frames.csv")
    if not os.path.exists(idx):
        print(f"no {idx}: skip nadir frames (fly run.ps1 -Mission first)")
        return
    from PIL import Image
    with open(idx, newline="") as f:
        rows = [r for r in csv.DictReader(f) if abs(float(r["z"]) - 5.0) < 0.1]   # at survey altitude
    pick = [rows[int(i)] for i in np.linspace(len(rows) * 0.2, len(rows) * 0.8, n)]
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 3.9))
    for ax, r in zip(axes, pick):
        ax.imshow(Image.open(os.path.join(frames_dir, r["file"])))
        ax.set_title(f"t = {float(r['t_sim']):.1f} s   x {float(r['x']):.1f} m, y {float(r['y']):.1f} m, "
                     f"z {float(r['z']):.1f} m", fontsize=9, loc="left")
        ax.set_axis_off()
    fig.suptitle("Nadir camera frames (1280×960, HFOV 65.5°, 2 Hz) over Rejiche Beach (Ayoub's Blender scene), Gazebo", x=0.01, ha="left")
    save(plt, fig, fig_dir, "nadir_frames")
    Image.open(os.path.join(frames_dir, rows[len(rows) // 2]["file"])).save(os.path.join(fig_dir, "gazebo_nadir_frame.png"))
    print("->", os.path.relpath(os.path.join(fig_dir, "gazebo_nadir_frame.png"), ROOT))


def chase_fig(fig_dir, chase_dir):
    """Middle chase-camera frame of the run as a full-size PNG."""
    files = sorted(f for f in os.listdir(chase_dir) if f.endswith(".jpg")) if os.path.isdir(chase_dir) else []
    if not files:
        print(f"no chase frames in {chase_dir}: skip chase view")
        return
    from PIL import Image
    Image.open(os.path.join(chase_dir, files[len(files) // 2])).save(os.path.join(fig_dir, "gazebo_chase_view.png"))
    print("->", os.path.relpath(os.path.join(fig_dir, "gazebo_chase_view.png"), ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--frames", default=os.path.join(SIM, "out", "frames"))
    ap.add_argument("--chase", default=os.path.join(SIM, "out", "frames_wind4_chase"))
    a = ap.parse_args()
    plt = setup()
    os.makedirs(a.figures, exist_ok=True)
    step_fig(plt, a.figures)
    wind_fig(plt, a.figures)
    nadir_fig(plt, a.figures, a.frames)
    chase_fig(a.figures, a.chase)


if __name__ == "__main__":
    main()

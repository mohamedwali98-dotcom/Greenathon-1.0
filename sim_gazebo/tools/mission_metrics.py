#!/usr/bin/env python3
"""Mission metrics + plots from flight logs (Gazebo and/or the 6-DOF fallback, same log format).

    python sim_gazebo/tools/mission_metrics.py [--log results/gazebo_mission_log.csv ...]
        [--label gazebo ...] [--mission sim_gazebo/missions/survey.csv]
Writes results/gazebo_metrics.csv (one row per log) and figures/gazebo_{path,altitude,speed,crosstrack,step,power}.png.

Metrics (survey phase = the CSV legs): cross-track error to the planned legs (RMS, max), altitude inside
3..7 m (share of samples, min/max) and RMS altitude error, ground speed (max of a 0.2 s moving average,
share <= 2 m/s), x-step overshoot / 5 % settle time / 10-90 % rise time, rotor power from momentum theory
P = T^1.5 / sqrt(2 rho A) / FM (FM = 0.6 assumed) -> energy for the survey and the whole flight, J/m^2 of
surveyed area, share of a 4S 650 mAh battery (electrical = rotor / 0.75), hover endurance.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..")
ROOT = os.path.join(SIM, "..")
sys.path.insert(0, SIM)
from fc import mission as M  # noqa: E402
from fc.flight import FlightPlan  # noqa: E402
from fc.vehicle import Vehicle  # noqa: E402

RHO, FM = 1.225, 0.6
BATTERY_J = 14.8 * 0.65 * 3600          # 4S 650 mAh (assumed, see README)
ETA = 0.75                              # motor + ESC efficiency (assumed): electrical = rotor power / ETA
COLORS = {"gazebo": "#257de0", "6-DOF": "#f47230", "gazebo-wind4": "#00b894", "6-DOF-wind4": "#f2a600"}   # fixed slots
REF_COLOR, BAND_COLOR, INK = "#6b6b6b", "#e8e8e8", "#3b3b3b"


def cross_track(points_xy, segments):
    """Horizontal distance from each point to the nearest planned leg [m]."""
    pts = np.asarray(points_xy, float)[:, :2]
    best = np.full(len(pts), np.inf)
    for p0, p1 in segments:
        a, b = np.asarray(p0, float)[:2], np.asarray(p1, float)[:2]
        d = b - a
        L2 = float(d @ d)
        s = np.zeros(len(pts)) if L2 < 1e-12 else np.clip((pts - a) @ d / L2, 0, 1)
        best = np.minimum(best, np.linalg.norm(pts - (a + s[:, None] * d), axis=1))
    return best


def step_metrics(t, y, y0, y1, band=0.05):
    """Overshoot [% of the step], settle time into +-band*step [s], 10-90 % rise time [s]; t from the step."""
    t, y = np.asarray(t, float) - t[0], np.asarray(y, float)
    step = y1 - y0
    e = (y - y0) / step                                 # normalised response, 0 -> 1
    over = max(0.0, (e.max() - 1.0) * 100.0)
    outside = np.nonzero(np.abs(e - 1.0) > band)[0]
    settle = 0.0 if len(outside) == 0 else (t[outside[-1] + 1] if outside[-1] + 1 < len(t) else math.inf)
    i10, i90 = np.argmax(e >= 0.1), np.argmax(e >= 0.9)
    rise = t[i90] - t[i10] if e.max() >= 0.9 else math.inf
    return over, float(settle), float(rise)


def rotor_power(w, veh, fm=FM):
    """Total induced rotor power [W] per sample from rotor speeds (N x 4), momentum theory / figure of merit."""
    T = veh.k_f * np.asarray(w, float) ** 2
    disk = math.pi * veh.rotor_radius ** 2
    return (T ** 1.5).sum(axis=1) / math.sqrt(2 * RHO * disk) / fm


def survey_area(segments, swath):
    """Bounding box of the legs, widened by one camera swath across the lanes (y) [m^2]."""
    pts = np.array([p for seg in segments for p in seg])
    return float(np.ptp(pts[:, 0]) * (np.ptp(pts[:, 1]) + swath))


def read_log(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return {k: (v if k == "phase" else v.astype(float)) for k, v in cols.items()}


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same") if len(x) > n else x


def analyse(log, plan, wps, veh):
    surv = log["phase"] == "survey"
    t = log["t"]
    dt = np.median(np.diff(t))
    xy = np.c_[log["x"], log["y"]]
    ct = cross_track(xy[surv], plan.survey_segments)
    z = log["z"][surv]
    n = max(1, round(0.2 / dt))
    gs = smooth(np.hypot(log["vx"], log["vy"]), n)
    p = rotor_power(np.c_[log["w0"], log["w1"], log["w2"], log["w3"]], veh)
    air = log["phase"] != "done"
    e_all = float(np.sum(p[air]) * dt)
    e_surv = float(np.sum(p[surv]) * dt)
    swath = M.footprint(wps[0].z)[0]
    area = survey_area(plan.survey_segments, swath)
    out = {
        "survey_s": round(float(surv.sum() * dt), 1),
        "xtrack_rms_m": round(float(np.sqrt(np.mean(ct ** 2))), 4), "xtrack_max_m": round(float(ct.max()), 4),
        "alt_in_band_pct": round(100 * float(np.mean((z >= M.Z_MIN) & (z <= M.Z_MAX))), 2),
        "alt_min_m": round(float(z.min()), 3), "alt_max_m": round(float(z.max()), 3),
        "alt_rms_err_m": round(float(np.sqrt(np.mean((z - log["rz"][surv]) ** 2))), 4),
        "speed_max_ms": round(float(gs[surv].max()), 3),
        "speed_le_2_pct": round(100 * float(np.mean(gs[surv] <= M.V_MAX)), 2),
        "speed_mean_ms": round(float(gs[surv].mean()), 3),
    }
    st = log["phase"] == "step_x"
    if st.any():
        x0 = log["x"][np.nonzero(st)[0][0] - 1]
        over, settle, rise = step_metrics(t[st], log["x"][st], x0, log["rx"][st][0])
        out |= {"step_overshoot_pct": round(over, 2), "step_settle_s": round(settle, 2), "step_rise_s": round(rise, 2)}
    out |= {
        "hover_power_W": round(float(np.median(p[log["phase"] == "hold"])), 2) if (log["phase"] == "hold").any() else "",
        "survey_energy_J": round(e_surv, 1), "flight_energy_J": round(e_all, 1),
        "survey_area_m2": round(area, 1), "survey_J_per_m2": round(e_surv / area, 3),
        "flight_J_per_m2": round(e_all / area, 3), "flight_elec_J": round(e_all / ETA, 1),
        "battery_used_pct": round(100 * e_all / ETA / BATTERY_J, 2),
        "endurance_min": round(BATTERY_J * ETA / float(np.median(p[log["phase"] == "survey"])) / 60, 1),
    }
    return out, {"ct": ct, "gs": gs, "p": p}


def plots(runs, plan, wps, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "legend.frameon": False})
    os.makedirs(fig_dir, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"gazebo_{name}.png"), dpi=150)
        plt.close(fig)

    def phase_t(log, phase):
        m = log["phase"] == phase
        return log["t"][m], m

    swath = M.footprint(wps[0].z)[0]
    # 1. path, top view, with the camera swath
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for p0, p1 in plan.survey_segments:
        if abs(p1[1] - p0[1]) < 1e-6:
            ax.fill_between([min(p0[0], p1[0]), max(p0[0], p1[0])], p0[1] - swath / 2, p0[1] + swath / 2,
                            color="#cce3fd", alpha=0.35, lw=0)
    seg = np.array([plan.survey_segments[0][0]] + [s[1] for s in plan.survey_segments])
    ax.plot(seg[:, 0], seg[:, 1], ls="--", color=REF_COLOR, lw=1.5, label="planned legs")
    for label, log, _ in runs:
        ax.plot(log["x"], log["y"], color=COLORS.get(label, "#257de0"), lw=2, label=f"flown ({label})")
    ax.plot([w.x for w in wps], [w.y for w in wps], "o", ms=5, color=INK, label="waypoints")
    ax.plot(0, 0, "s", ms=8, color=INK)
    ax.annotate("home", (0, 0), xytext=(4, -12), textcoords="offset points", color=INK)
    ax.set_aspect("equal")
    ax.set_xlabel("x east [m]")
    ax.set_ylabel("y north [m]")
    ax.set_title("Survey path, top view (shading: nadir camera swath at 60 % side overlap)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "path")

    # 2. altitude with the 3..7 m band
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axhspan(M.Z_MIN, M.Z_MAX, color=BAND_COLOR, lw=0, label="survey band 3–7 m")
    log0 = runs[0][1]
    ax.plot(log0["t"], log0["rz"], ls="--", color=REF_COLOR, lw=1.5, label="reference")
    for label, log, _ in runs:
        ax.plot(log["t"], log["z"], color=COLORS.get(label, "#257de0"), lw=2, label=label)
    ts, _ = phase_t(log0, "survey")
    ax.axvspan(ts[0], ts[-1], color="#cce3fd", alpha=0.25, lw=0)
    ax.text(ts[0] + 1, 0.3, "survey phase", color=INK)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("altitude [m]")
    ax.set_title("Altitude hold", loc="left")
    ax.legend(loc="upper right", ncols=4)
    save(fig, "altitude")

    # 3. ground speed
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axhline(M.V_MAX, color="#ec4647", lw=1.2, ls=":")
    ax.text(log0["t"][-1], M.V_MAX + 0.05, "limit 2 m/s", color=INK, ha="right")
    ax.plot(log0["t"], np.hypot(log0["rvx"], log0["rvy"]), ls="--", color=REF_COLOR, lw=1.5, label="reference")
    for label, log, d in runs:
        ax.plot(log["t"], d["gs"], color=COLORS.get(label, "#257de0"), lw=1.6, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("ground speed [m/s]")
    ax.set_ylim(0, 2.6)
    ax.set_title("Ground speed (0.2 s moving average; spike near 10 s = raw 2 m step test)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=5)
    save(fig, "speed")

    # 4. cross-track
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for label, log, d in runs:
        ts, _ = phase_t(log, "survey")
        ax.plot(ts, d["ct"] * 100, color=COLORS.get(label, "#257de0"), lw=1.6, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("cross-track error [cm]")
    ax.set_title("Path-tracking error on the survey legs", loc="left")
    if len(runs) > 1:
        ax.legend(loc="upper right")
    save(fig, "crosstrack")

    # 5. x step response
    if (log0["phase"] == "step_x").any():
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for label, log, _ in runs:
            ts, m = phase_t(log, "step_x")
            i0 = np.nonzero(m)[0][0]
            ax.plot(ts - ts[0], log["x"][m] - log["x"][i0 - 1], color=COLORS.get(label, "#257de0"), lw=2, label=label)
        ax.axhline(log0["rx"][log0["phase"] == "step_x"][0] - log0["x"][np.nonzero(log0["phase"] == "step_x")[0][0] - 1],
                   ls="--", color=REF_COLOR, lw=1.5, label="setpoint")
        ax.set_xlabel("time since step [s]")
        ax.set_ylabel("x displacement [m]")
        ax.set_title("2 m position step at 5 m altitude", loc="left")
        ax.legend(loc="lower right")
        save(fig, "step")

    # 6. rotor power
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for label, log, d in runs:
        ax.plot(log["t"], smooth(d["p"], 10), color=COLORS.get(label, "#257de0"), lw=1.6, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("rotor power [W]")
    ax.set_title("Induced rotor power (momentum theory, FM 0.6)", loc="left")
    if len(runs) > 1:
        ax.legend(loc="upper right")
    save(fig, "power")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", nargs="+", default=[os.path.join(ROOT, "results", "gazebo_mission_log.csv")])
    ap.add_argument("--label", nargs="+", default=None)
    ap.add_argument("--mission", default=os.path.join(SIM, "missions", "survey.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "gazebo_metrics.csv"))
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    labels = a.label or ["gazebo" if "sixdof" not in p else "6-DOF" for p in a.log]
    veh = Vehicle.load()
    wps = M.validate(M.read_csv(a.mission))
    runs, table = [], []
    for label, path in zip(labels, a.log):
        log = read_log(path)
        home = (log["x"][0], log["y"][0], log["z"][0])
        plan = FlightPlan(home, wps)
        res, data = analyse(log, plan, wps, veh)
        w = np.hypot(log["wind_x"], log["wind_y"])
        table.append({"run": label, "log": os.path.relpath(path, ROOT).replace("\\", "/"),
                      "wind_mean_ms": round(float(w.mean()), 2), "wind_max_ms": round(float(w.max()), 2)} | res)
        runs.append((label, log, data))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(table)
    for row in table:
        print(", ".join(f"{k}={v}" for k, v in row.items()))
    plots(runs, FlightPlan((runs[0][1]["x"][0], runs[0][1]["y"][0], runs[0][1]["z"][0]), wps), wps, a.figures)
    print(f"-> {a.out}, {a.figures}/gazebo_*.png")


if __name__ == "__main__":
    main()

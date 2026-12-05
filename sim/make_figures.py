"""Report figures for the simulated mission (figures/sim_*.png).

    python sim/make_figures.py                      # synthetic tiles + mock detector
    python sim/make_figures.py --images <test dir> --coco <json> [--detector ultralytics --weights best.pt]

Same world/detector options as run_demo.py, so the figures can be regenerated with the
real test images and the real model. The multi-run litter map comes from run_demo.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

from fly_mission import MissionConfig, fly, plan_lawnmower, render_frame, split_strips
from geo import Camera, Pose, footprint_m, gsd_m, local_to_pixel, spacing_m
from litter_map import PALETTE
from run_demo import ROOT, MIN_DET_PX, add_world_args, load_world_from_args, make_detector, run_mission

FIGURES = ["sim_lawnmower_path.png", "sim_swarm_strips.png", "sim_noise_frames.png",
           "sim_gsd_footprint_vs_altitude.png", "sim_altitude_effect.png", "sim_zone_density.png"]
INK, MUTED, GT_GREY = "#222222", "#666666", "#9c9c9c"
ALTS = [3, 5, 7, 10]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED), ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def _beach(ax, world, alpha=0.6):
    w_m, h_m = world.size_m
    ax.imshow(world.raster[:, :, ::-1], extent=(0, w_m, -h_m, 0), alpha=alpha)
    ax.set_xlim(0, w_m), ax.set_ylim(-h_m, 0)
    ax.set_xlabel("East (m) from GCP", fontsize=8), ax.set_ylabel("North (m)", fontsize=8)
    ax.tick_params(labelsize=8)


def _corners(p: Pose, cam: Camera):
    from geo import pixel_to_local
    u = np.array([0, cam.image_w, cam.image_w, 0], float)
    v = np.array([0, 0, cam.image_h, cam.image_h], float)
    e, n = pixel_to_local(u, v, p, cam)
    return np.stack([e, n], 1)


def fig_lawnmower(world, path, alt=5.0, cfg=None):
    cfg = cfg or MissionConfig(alt=alt)
    cam = cfg.cam
    w_m, h_m = world.size_m
    poses = plan_lawnmower((0.0, -h_m, w_m, 0.0), alt, cam, cfg.side, cfg.front)
    fw, fh = footprint_m(alt, cam)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    _beach(ax, world, 0.5)
    lines = sorted({p.n for p in poses}, reverse=True)
    for k, n in enumerate(lines[:2]):  # footprints of the first two lines show front + side overlap
        for p in [q for q in poses if q.n == n][::1]:
            ax.add_patch(Polygon(_corners(p, cam), closed=True, fill=False, lw=0.7,
                                 ec=PALETTE[k], alpha=0.8))
    xy = np.array([[p.e, p.n] for p in poses])
    ax.plot(xy[:, 0], xy[:, 1], "-", color=INK, lw=1.2, label="planned path (boustrophedon)")
    ax.plot(xy[:, 0], xy[:, 1], "o", ms=2.5, color=INK, label=f"photo centres ({len(poses)} frames)")
    for i in range(0, len(xy) - 1, max(len(xy) // 12, 1)):
        ax.annotate("", xy[i + 1], xy[i], arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.plot([], [], "-", color=PALETTE[0], label="footprints, line 1")
    ax.plot([], [], "-", color=PALETTE[1], label="footprints, line 2")
    ax.set_title(f"Lawnmower plan at {alt:g} m: footprint {fw:.1f} m, GSD {gsd_m(alt, cam) * 100:.1f} cm/px, "
                 f"line spacing {spacing_m(fw, cfg.side):.2f} m ({cfg.side:.0%} side), "
                 f"photo spacing {spacing_m(fh, cfg.front):.2f} m ({cfg.front:.0%} front), {cfg.speed:g} m/s",
                 fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def fig_swarm(world, log, path):
    w_m, h_m = world.size_m
    fig, ax = plt.subplots(figsize=(11, 6.2))
    _beach(ax, world, 0.45)
    n = log.cfg.n_drones
    for d, (e0, n0, e1, n1) in enumerate(split_strips((0.0, -h_m, w_m, 0.0), n)):
        ax.add_patch(Rectangle((e0, n0), e1 - e0, n1 - n0, color=PALETTE[d], alpha=0.12, lw=0))
        ax.add_patch(Rectangle((e0, n0), e1 - e0, n1 - n0, fill=False, ec=PALETTE[d], lw=1.5))
        tr = np.array([[r.tel_pose.e, r.tel_pose.n] for r in log.frames if r.drone == d])
        tt = max(r.t for r in log.frames if r.drone == d)
        ax.plot(tr[:, 0], tr[:, 1], "-", color=PALETTE[d], lw=1.4,
                label=f"drone {d + 1}: strip {abs(n1 - n0):.1f} m, {len(tr)} frames, {tt / 60:.1f} min")
    ax.set_title(f"{n}-drone swarm at {log.cfg.alt:g} m: one strip each, one shared map "
                 f"(mission time {log.duration_s / 60:.1f} min, GPS tracks shown)", fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def _busiest_frame(world, cfg):
    """Fly the mission and keep the frame that shows the most ground-truth objects."""
    from detectors import GroundTruthDetector
    best = {}

    def keep(rec, frame):
        if len(rec.detections) > best.get("n", -1):
            best.update(n=len(rec.detections), rec=rec, frame=frame)
    fly(world, cfg, GroundTruthDetector(world, cfg.cam, recall=1.0, px_sigma=0.0), on_frame=keep)
    return best["rec"], best["frame"]


def fig_noise_frames(world, path, seed=0):
    rows = [("3 m, default exposure 1/250 s", MissionConfig(alt=3.0, seed=seed)),
            ("5 m, default exposure 1/250 s", MissionConfig(alt=5.0, seed=seed + 1)),
            ("3 m, long exposure 1/30 s (blur exaggerated)", MissionConfig(alt=3.0, exposure_s=1 / 30, seed=seed + 2))]
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.75 * len(rows)))
    for (label, cfg), ax in zip(rows, axes):
        rec, flown = _busiest_frame(world, cfg)
        cam, t = cfg.cam, rec.true_pose
        plan_yaw = 90.0 if np.cos(np.radians(t.yaw_deg - 90.0)) > 0 else 270.0  # lines fly E or W
        clean = render_frame(world, Pose(t.e, t.n, cfg.alt, plan_yaw), cam)
        blur = cfg.speed * cfg.exposure_s / gsd_m(t.alt, cam)
        ax[0].imshow(clean[:, :, ::-1]), ax[1].imshow(flown[:, :, ::-1]), ax[2].imshow(flown[:, :, ::-1])
        es = np.array([o["e"] for o in world.objects]), np.array([o["n"] for o in world.objects])
        ut, vt = local_to_pixel(*es, t, cam)          # where the objects really are
        um, vm = local_to_pixel(*es, rec.tel_pose, cam)  # where telemetry says they are
        vis = (ut >= 0) & (ut < cam.image_w) & (vt >= 0) & (vt < cam.image_h)
        ax[2].scatter(ut[vis], vt[vis], s=60, facecolors="none", edgecolors="white", lw=1.5, label="true position")
        ax[2].scatter(um[vis], vm[vis], s=40, marker="x", color=PALETTE[7], lw=2, label="placed by telemetry")
        for a, b, c, d in zip(ut[vis], vt[vis], um[vis], vm[vis]):
            ax[2].plot([a, c], [b, d], color=PALETTE[7], lw=1)
        de, dn = rec.tel_pose.e - t.e, rec.tel_pose.n - t.n
        ax[0].set_title(f"{label}\nclean: planned pose, no blur", fontsize=8)
        ax[1].set_title(f"as flown: alt {t.alt:.2f} m (plan {cfg.alt:g}), yaw {t.yaw_deg:.1f}°,\n"
                        f"blur {blur:.1f} px along track", fontsize=8)
        ax[2].set_title(f"GPS error {np.hypot(de, dn):.2f} m, baro {rec.tel_pose.alt - t.alt:+.2f} m,\n"
                        f"compass {rec.tel_pose.yaw_deg - t.yaw_deg:+.1f}°", fontsize=8)
        ax[2].legend(fontsize=6, loc="lower right")
        for a in ax:
            a.set_xticks([]), a.set_yticks([])
            a.set_xlim(0, cam.image_w), a.set_ylim(cam.image_h, 0)  # markers outside the frame are clipped
    fig.tight_layout(), fig.savefig(path, dpi=130), plt.close(fig)


def fig_gsd_vs_alt(path, cam=None, side=0.60, front=0.75):
    cam = cam or Camera()
    h = np.linspace(2, 12, 200)
    g = np.array([gsd_m(x, cam) for x in h]) * 100
    fw = np.array([footprint_m(x, cam)[0] for x in h])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    panels = [(g, "GSD (cm/px)", "GSD = H·sensor_w / (img_w·f)"),
              (g * MIN_DET_PX, "min. detectable size (cm)", f"≈ {MIN_DET_PX:g} px × GSD"),
              (fw, "footprint side (m)", f"lines {1 - side:.0%} and photos {1 - front:.0%} of it apart")]
    for ax, (y, ylab, sub) in zip(axes, panels):
        _style(ax)
        ax.axvspan(3, 7, color=PALETTE[0], alpha=0.08, lw=0)
        ax.plot(h, y, color=PALETTE[0], lw=2)
        for a in ALTS:
            ya = np.interp(a, h, y)
            ax.plot(a, ya, "o", ms=6, color=PALETTE[0], mec="white", mew=1.5)
            ax.annotate(f"{ya:.2f}" if ya < 10 else f"{ya:.1f}", (a, ya), textcoords="offset points",
                        xytext=(-6, 8), fontsize=8, color=INK)
        ax.set_xlabel("flight altitude (m)", fontsize=8), ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(sub, fontsize=8, color=MUTED)
    axes[0].axhspan(0.5, 1.25, color=PALETTE[5], alpha=0.10, lw=0)
    axes[0].text(2.2, 1.27, "target 0.5–1.25 cm/px", fontsize=7, color=MUTED)
    axes[1].text(3.1, axes[1].get_ylim()[1] * 0.92, "training band 3–7 m", fontsize=7, color=MUTED)
    fig.suptitle(f"Camera {cam.sensor_width_mm:g} mm sensor, f = {cam.focal_mm:g} mm, {cam.image_w} px", fontsize=9)
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def fig_altitude_effect(rows, path):
    a = np.array([r["alt_m"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    _style(axes[0])
    for k, (key, name) in enumerate([("recall", "recall"), ("precision", "precision")]):
        y = [r[key] for r in rows]
        axes[0].plot(a, y, "-o", color=PALETTE[k], lw=2, ms=6, mec="white", mew=1.5, label=name)
        axes[0].annotate(name, (a[-1], y[-1]), textcoords="offset points", xytext=(6, 6 if k == 0 else -12),
                         fontsize=8, color=INK)
    axes[0].set_ylim(0, 1.05), axes[0].set_ylabel("map vs ground truth", fontsize=8)
    axes[0].legend(fontsize=7, loc="lower left")
    for ax, key, ylab in [(axes[1], "loc_err_mean_m", "mean localisation error (m)"),
                          (axes[2], "n_frames", "frames to cover the beach")]:
        _style(ax)
        y = [r[key] for r in rows]
        ax.plot(a, y, "-o", color=PALETTE[0], lw=2, ms=6, mec="white", mew=1.5)
        for x, v in zip(a, y):
            ax.annotate(f"{v:.2f}" if key != "n_frames" else f"{v:d}", (x, v), textcoords="offset points",
                        xytext=(-6, 8), fontsize=8, color=INK)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_ylim(0, max(y) * 1.2)
    for ax in axes:
        ax.set_xlabel("flight altitude (m)", fontsize=8), ax.set_xticks(a)
    fig.suptitle("Altitude effect (single drone, same beach, same noise model)", fontsize=9)
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def fig_zone_density(world, run, path):
    gt, pr = run["dens_gt"], run["dens_pred"]
    nz, nc = gt.shape
    fig, axes = plt.subplots(1, nz, figsize=(3.1 * nz, 3.8), sharey=True)
    x = np.arange(nc)
    for z, ax in enumerate(np.atleast_1d(axes)):
        _style(ax)
        ax.bar(x - 0.2, gt[z], 0.38, color=GT_GREY, label="ground truth")
        ax.bar(x + 0.2, pr[z], 0.38, color=PALETTE[0], label="drone map")
        ax.set_xticks(x, world.classes, rotation=60, fontsize=7)
        ax.set_title(f"zone {z + 1}", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("items per 100 m²", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Litter density per class per zone, run {run['name']} (zones split the beach along East)", fontsize=9)
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_world_args(ap)
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--zones", type=int, default=4)
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--swarm", type=int, default=3)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    world = load_world_from_args(a)

    rows, runs = [], {}
    for i, alt in enumerate(ALTS):
        cfg = MissionConfig(alt=alt, seed=a.seed + i)
        row, run = run_mission(world, cfg, make_detector(a, world, cfg, a.seed + i), f"alt{alt:g}m_x1",
                               a.radius, a.zones, None, None)
        rows.append(row), runs.update({alt: run})
    cfg = MissionConfig(alt=5.0, n_drones=a.swarm, seed=a.seed + len(ALTS))
    _, swarm = run_mission(world, cfg, make_detector(a, world, cfg, cfg.seed), f"alt5m_x{a.swarm}",
                           a.radius, a.zones, None, None)

    fig_lawnmower(world, out / FIGURES[0])
    fig_swarm(world, swarm["log"], out / FIGURES[1])
    fig_noise_frames(world, out / FIGURES[2], a.seed)
    fig_gsd_vs_alt(out / FIGURES[3])
    fig_altitude_effect(rows, out / FIGURES[4])
    fig_zone_density(world, runs[5], out / FIGURES[5])
    print("wrote", ", ".join(str(out / f) for f in FIGURES))


if __name__ == "__main__":
    main()

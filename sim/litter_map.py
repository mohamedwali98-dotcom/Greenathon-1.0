"""Turn a flown mission into a litter map and the numbers a real survey reports.

georeference: frame pixel -> metres (GSD from telemetry altitude) -> rotate by yaw -> WGS84.
dedupe:       merge views of the same object across overlapping frames (same class, within radius).
match_to_truth, zone_density, survey_metrics: count and localisation error, litter density per
class per zone (items / 100 m^2), real-time margin (FPS achieved / FPS needed), J/img and J/m^2.
"""
from __future__ import annotations

import math

import numpy as np

from geo import local_to_wgs84, pixel_to_local

# Categorical colours in fixed order (one per class / drone), validated reference palette.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def match_label(label: str, classes: list[str]) -> int:
    """Class index by case-insensitive prefix either way ('Cardboar' -> 'Cardboard'); -1 if none."""
    lab = label.strip().lower()
    for i, c in enumerate(classes):
        c = c.lower()
        if lab and (c.startswith(lab) or lab.startswith(c)):
            return i
    return -1


def georeference(log, world) -> list[dict]:
    cam = log.cfg.cam
    out = []
    for r in log.frames:
        for d in r.detections:
            e, n = pixel_to_local(d.u, d.v, r.tel_pose, cam)
            lat, lon = local_to_wgs84(e, n, world.lat0, world.lon0)
            out.append({"drone": r.drone, "t": r.t, "label": d.label, "cls": match_label(d.label, world.classes),
                        "score": d.score, "e": float(e), "n": float(n), "lat": float(lat), "lon": float(lon)})
    return out


def dedupe(points: list[dict], radius: float = 1.5) -> list[dict]:
    """Greedy clustering, highest score first: a point joins the nearest same-class cluster whose
    running mean lies within `radius`, else starts a new one."""
    clusters: list[dict] = []
    for p in sorted(points, key=lambda q: -q["score"]):
        best, best_d = None, radius
        for c in clusters:
            if c["cls"] == p["cls"]:
                d = math.hypot(c["e"] - p["e"], c["n"] - p["n"])
                if d <= best_d:
                    best, best_d = c, d
        if best is None:
            clusters.append({"cls": p["cls"], "e": p["e"], "n": p["n"], "score": p["score"], "n_views": 1})
        else:
            k = best["n_views"]
            best["e"] = (best["e"] * k + p["e"]) / (k + 1)
            best["n"] = (best["n"] * k + p["n"]) / (k + 1)
            best["n_views"] = k + 1
    return clusters


def match_to_truth(gt: list[dict], pred: list[dict], radius: float = 1.5) -> dict:
    """Greedy one-to-one matching by distance, same class, within radius."""
    pairs = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if g["cls"] == p["cls"]:
                d = math.hypot(g["e"] - p["e"], g["n"] - p["n"])
                if d <= radius:
                    pairs.append((d, i, j))
    used_g, used_p, errs, matched = set(), set(), [], []
    for d, i, j in sorted(pairs):
        if i not in used_g and j not in used_p:
            used_g.add(i), used_p.add(j)
            errs.append(d)
            matched.append((i, j))
    return {"tp": len(errs), "fp": len(pred) - len(errs), "fn": len(gt) - len(errs),
            "loc_err_m": errs, "matched": matched}


def zone_density(points: list[dict], rect, n_zones: int, n_classes: int) -> np.ndarray:
    """Items per 100 m^2, shape (n_zones, n_classes); zones split the area along East (beach length)."""
    e0, n0, e1, n1 = rect
    counts = np.zeros((n_zones, n_classes))
    width = (e1 - e0) / n_zones
    for p in points:
        if 0 <= p["cls"] < n_classes and e0 <= p["e"] <= e1 and n0 <= p["n"] <= n1:
            counts[min(int((p["e"] - e0) / width), n_zones - 1), p["cls"]] += 1
    return counts / (width * (n1 - n0)) * 100.0


def survey_metrics(log, board_fps: float | None, board_watts: float | None) -> dict:
    """board_fps / board_watts: measured on the phone (deploy/ bench). Without board_fps the
    detector's own latency is used; without board_watts energy is NaN."""
    lat = np.array([r.infer_s for r in log.frames], float)
    fps = board_fps if board_fps else (1.0 / float(np.median(lat)) if len(lat) else float("nan"))
    j_img = board_watts / fps if board_watts else float("nan")
    return {"n_frames": len(log.frames), "fps_needed": log.fps_needed, "fps_achieved": fps,
            "rt_margin": fps / log.fps_needed, "J_per_img": j_img,
            "J_per_m2": j_img * len(log.frames) / log.area_m2,
            "duration_s": log.duration_s, "path_m": log.path_m, "area_m2": log.area_m2}


def plot_map(world, runs: list[dict], path, n_zones: int) -> None:
    """runs: [{"name", "log", "pred", "match"}]. One panel per run over the mosaic."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w_m, h_m = world.size_m
    ncol = min(len(runs), 2)
    nrow = math.ceil(len(runs) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 7.5 * nrow * h_m / w_m + 1.2), squeeze=False)
    rgb = world.raster[:, :, ::-1]
    gt = world.objects
    for ax, run in zip(axes.flat, runs):
        ax.imshow(rgb, extent=(0, w_m, -h_m, 0), alpha=0.55)
        log = run["log"]
        for d in sorted({r.drone for r in log.frames}):
            tr = np.array([[r.tel_pose.e, r.tel_pose.n] for r in log.frames if r.drone == d])
            ax.plot(tr[:, 0], tr[:, 1], "-", lw=0.7, alpha=0.6, color="#555555",
                    label="GPS track" if d == 0 else None)
        ax.scatter([o["e"] for o in gt], [o["n"] for o in gt], s=40, facecolors="none",
                   edgecolors="black", lw=0.8, label="ground truth")
        pred = run["pred"]
        for k, name in enumerate(world.classes):
            pk = [p for p in pred if p["cls"] == k]
            ax.scatter([p["e"] for p in pk], [p["n"] for p in pk], s=18, marker="x", lw=1.5,
                       color=PALETTE[k % len(PALETTE)], label=f"map: {name}")
        for k in range(1, n_zones):
            ax.axvline(w_m * k / n_zones, color="white", ls="--", lw=0.8)
        m = run["match"]
        err = np.mean(m["loc_err_m"]) if m["loc_err_m"] else float("nan")
        ax.set_title(f"{run['name']}: GT {len(gt)}, map {len(pred)}, TP {m['tp']}, "
                     f"mean loc. err {err:.2f} m", fontsize=9)
        ax.set_xlim(0, w_m), ax.set_ylim(-h_m, 0)
        ax.set_xlabel(f"East (m) from GCP {world.lat0:.5f} N {world.lon0:.5f} E"), ax.set_ylabel("North (m)")
        ax.legend(fontsize=6, loc="lower right", ncol=2)
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

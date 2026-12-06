"""Tier 1 simulated survey (M3.8): build the beach, fly it at several altitudes plus a swarm,
map the litter, compare with ground truth.

Mock mission (synthetic tiles, ground-truth detector):
    python sim/run_demo.py
Real test images + real model on the laptop:
    python sim/run_demo.py --images <test dir> --coco <test dir>/_annotations.coco.json \
        --detector ultralytics --weights best.pt --board-fps <phone FPS> --board-watts <phone W>

Writes results/sim_mission.csv, results/sim_zone_density.csv, figures/sim_litter_map.png.
"""
from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import cv2
import numpy as np

from detectors import GroundTruthDetector
from fly_mission import MissionConfig, fly
from geo import footprint_m, gsd_m, spacing_m
from litter_map import dedupe, georeference, match_to_truth, plot_map, survey_metrics, zone_density
from make_world import build_world, write_synthetic_dataset

ROOT = Path(__file__).resolve().parents[1]
MIN_DET_PX = 4.5  # minimum detectable size ~ 4-5 px x GSD


def run_mission(world, cfg: MissionConfig, detector, name: str, radius: float, n_zones: int,
                board_fps: float | None, board_watts: float | None, on_frame=None):
    log = fly(world, cfg, detector, on_frame=on_frame)
    raw = georeference(log, world)
    pred = dedupe(raw, radius)
    gt = world.objects
    m = match_to_truth(gt, pred, radius)
    s = survey_metrics(log, board_fps, board_watts)
    fw, fh = footprint_m(cfg.alt, cfg.cam)
    g = gsd_m(cfg.alt, cfg.cam)
    errs = np.array(m["loc_err_m"])
    row = {"run": name, "alt_m": cfg.alt, "n_drones": cfg.n_drones, "speed_mps": cfg.speed,
           "gsd_cm": round(g * 100, 3), "footprint_m": round(fw, 2),
           "min_detectable_cm": round(MIN_DET_PX * g * 100, 1),
           "line_spacing_m": round(spacing_m(fw, cfg.side), 2), "photo_spacing_m": round(spacing_m(fh, cfg.front), 2),
           "n_frames": s["n_frames"], "duration_s": round(s["duration_s"], 1), "path_m": round(s["path_m"], 1),
           "area_m2": round(s["area_m2"], 1), "n_raw_detections": len(raw),
           "n_gt": len(gt), "n_pred": len(pred), "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
           "precision": round(m["tp"] / max(len(pred), 1), 3), "recall": round(m["tp"] / max(len(gt), 1), 3),
           "count_err_pct": round(100 * (len(pred) - len(gt)) / max(len(gt), 1), 1),
           "loc_err_mean_m": round(float(errs.mean()), 3) if len(errs) else float("nan"),
           "loc_err_p95_m": round(float(np.percentile(errs, 95)), 3) if len(errs) else float("nan"),
           "fps_needed": round(s["fps_needed"], 3), "fps_achieved": round(s["fps_achieved"], 2),
           "rt_margin": s["fps_achieved"] / s["fps_needed"], "board_watts": board_watts,
           "J_per_img": s["J_per_img"], "J_per_m2": s["J_per_m2"]}
    for k, c in enumerate(world.classes):
        row[f"n_gt_{c}"] = sum(o["cls"] == k for o in gt)
        row[f"n_pred_{c}"] = sum(p["cls"] == k for p in pred)
    w_m, h_m = world.size_m
    rect = (0.0, -h_m, w_m, 0.0)
    nc = len(world.classes)
    run = {"name": name, "log": log, "pred": pred, "match": m,
           "dens_gt": zone_density(gt, rect, n_zones, nc), "dens_pred": zone_density(pred, rect, n_zones, nc)}
    return row, run


def load_world_from_args(a):
    """Real tiles (--images/--coco) or synthetic stand-ins (--synthetic N)."""
    if a.images:
        return build_world(a.images, a.coco, a.cols, a.world_gsd, a.max_images)
    tmp = Path(tempfile.mkdtemp(prefix="sim_synth_"))
    img_dir, coco = write_synthetic_dataset(tmp, n_images=a.synthetic, seed=a.seed)
    return build_world(img_dir, coco, a.cols, a.world_gsd)


def make_detector(a, world, cfg, seed):
    if a.detector == "mock":
        return GroundTruthDetector(world, cfg.cam, recall=a.recall, seed=seed,
                                   latency_s=a.mock_latency_ms / 1000.0)
    from detectors import UltralyticsDetector
    return UltralyticsDetector(a.weights)


def add_world_args(ap):
    ap.add_argument("--images", help="test image folder (Rayen's data/); omit for synthetic tiles")
    ap.add_argument("--coco", help="COCO JSON of those images")
    ap.add_argument("--synthetic", type=int, default=32, help="number of synthetic tiles if no --images")
    ap.add_argument("--max-images", type=int, default=32)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--world-gsd", type=float, default=0.01, help="m/px of the source tiles")
    ap.add_argument("--detector", choices=["mock", "ultralytics"], default="mock")
    ap.add_argument("--weights", help="model for --detector ultralytics")
    ap.add_argument("--recall", type=float, default=0.9, help="mock detector recall")
    ap.add_argument("--mock-latency-ms", type=float, default=125.0,
                    help="mock per-frame board latency (placeholder ~8 FPS until the phone is measured)")
    ap.add_argument("--seed", type=int, default=0)


def _frame_saver(out_dir: Path, cam):
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(rec, frame):
        img = frame.copy()
        for d in rec.detections:
            r = max(int(d.w_px / 2), 4)
            cv2.rectangle(img, (int(d.u) - r, int(d.v) - r), (int(d.u) + r, int(d.v) + r), (0, 255, 255), 2)
            cv2.putText(img, d.label, (int(d.u) - r, int(d.v) - r - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(img, f"drone {rec.drone} t={rec.t:6.1f}s alt={rec.tel_pose.alt:4.1f}m "
                         f"yaw={rec.tel_pose.yaw_deg:5.1f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imwrite(str(out_dir / f"d{rec.drone}_{rec.t:08.2f}.jpg"), img)
    return save


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--altitudes", type=float, nargs="+", default=[3, 5, 7, 10])
    ap.add_argument("--swarm", type=int, default=3, help="drones in the swarm run (0 = skip)")
    ap.add_argument("--swarm-alt", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--board-fps", type=float, help="measured board FPS (overrides detector latency)")
    ap.add_argument("--board-watts", type=float, default=4.0, help="board power, W (placeholder until measured)")
    ap.add_argument("--radius", type=float, default=1.5, help="de-dup and match radius, m")
    ap.add_argument("--zones", type=int, default=4)
    ap.add_argument("--frames-dir", help="save annotated frames per run here (for the pitch video)")
    ap.add_argument("--csv", default=str(ROOT / "results" / "sim_mission.csv"))
    ap.add_argument("--zones-csv", default=str(ROOT / "results" / "sim_zone_density.csv"))
    ap.add_argument("--fig", default=str(ROOT / "figures" / "sim_litter_map.png"))
    add_world_args(ap)
    a = ap.parse_args(argv)

    world = load_world_from_args(a)
    print(f"world {world.size_m[0]:.1f} x {world.size_m[1]:.1f} m, {len(world.objects)} objects, "
          f"anchor {world.lat0:.5f} N {world.lon0:.5f} E")

    plans = [(alt, 1) for alt in a.altitudes] + ([(a.swarm_alt, a.swarm)] if a.swarm else [])
    rows, runs = [], []
    for i, (alt, n) in enumerate(plans):
        cfg = MissionConfig(alt=alt, speed=a.speed, n_drones=n, seed=a.seed + i)
        det = make_detector(a, world, cfg, a.seed + i)
        name = f"alt{alt:g}m_x{n}"
        saver = _frame_saver(Path(a.frames_dir) / name, cfg.cam) if a.frames_dir else None
        row, run = run_mission(world, cfg, det, name, a.radius, a.zones, a.board_fps, a.board_watts, saver)
        row["fps_source"] = "board" if a.board_fps else (f"mock {a.mock_latency_ms:g} ms" if a.detector == "mock" else "laptop")
        row["watts_source"] = "given" if a.board_watts else "none"
        rows.append(row), runs.append(run)
        print(f"{name:>10}: {row['n_frames']:4d} frames, GT {row['n_gt']}, map {row['n_pred']}, TP {row['tp']}, "
              f"loc err {row['loc_err_mean_m']} m, RT margin {row['rt_margin']:.2f}x, {row['J_per_m2']:.2f} J/m2")

    for p in (a.csv, a.zones_csv, a.fig):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(), wr.writerows(rows)
    with open(a.zones_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["run", "zone", "class", "gt_per_100m2", "pred_per_100m2"])
        for run in runs:
            for z in range(a.zones):
                for k, c in enumerate(world.classes):
                    wr.writerow([run["name"], z, c, round(run["dens_gt"][z, k], 3), round(run["dens_pred"][z, k], 3)])
    plot_map(world, runs, a.fig, a.zones)
    print(f"wrote {a.csv}, {a.zones_csv}, {a.fig}")


if __name__ == "__main__":
    main()

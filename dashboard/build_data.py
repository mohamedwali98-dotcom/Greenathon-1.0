"""Precompute the data the jury dashboard reads: results tables and one flown mission.

    python dashboard/build_data.py [--mock] [--alt 5] [--seed 0]

Writes dashboard/web/data/{results.json, mission.json, world.jpg}.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2  # noqa: E402

from fly_mission import MissionConfig, fly  # noqa: E402
from geo import footprint_m  # noqa: E402
from litter_map import dedupe, georeference, match_label, match_to_truth, survey_metrics  # noqa: E402
from run_demo import add_world_args, load_world_from_args, make_detector  # noqa: E402

CLASSES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
TABLES = ["bench_phone", "sim_mission", "sim_zone_density", "llm_priority", "gazebo_metrics",
          "multiarch", "seeds_test", "quant_loss", "model_complexity", "model_complexity_rayen_f1"]
DEFAULT_IMAGES = ROOT / "data/balanced_dataset/dataset_balanced_5D/test"
DEFAULT_WEIGHTS = ROOT / "deploy/models/R4_final/best.pt"
OUT = Path(__file__).resolve().parent / "web" / "data"


def _coerce(v: str):
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _coerce(v) for k, v in row.items()} for row in csv.DictReader(f)]


def build_results(results_dir: Path) -> dict:
    results_dir = Path(results_dir)
    out = {t: _read_csv(results_dir / f"{t}.csv") for t in TABLES}
    out["runs"] = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                   for p in sorted(results_dir.glob("R*_s0.json"))}
    out["int8_full_check"] = json.loads((results_dir / "int8_full_check.json").read_text(encoding="utf-8"))
    return out


def _canon_classes(classes: list[str]) -> list[str]:
    return [CLASSES[i] if (i := match_label(c, CLASSES)) >= 0 else c for c in classes]


def build_mission(world, cfg: MissionConfig, detector, radius: float = 1.5, run: str | None = None,
                  detector_name: str = "") -> dict:
    log = fly(world, cfg, detector)
    raw = georeference(log, world)
    pred = dedupe(raw, radius)
    m = match_to_truth(world.objects, pred, radius)
    it = iter(raw)
    frames = []
    for r in log.frames:
        dets = []
        for _ in r.detections:
            p = next(it)
            if p["cls"] >= 0:
                dets.append({"cls": p["cls"], "score": round(p["score"], 3),
                             "e": round(p["e"], 3), "n": round(p["n"], 3)})
        t = r.tel_pose
        frames.append({"t": round(r.t, 3), "e": round(t.e, 3), "n": round(t.n, 3),
                       "alt": round(t.alt, 3), "yaw": round(t.yaw_deg, 2), "dets": dets})
    frames.sort(key=lambda f: f["t"])
    w, h = world.size_m
    n_gt = len(world.objects)
    s = survey_metrics(log, None, None)
    survey = {k: (None if v != v else v) for k, v in s.items()}  # NaN -> null
    return {
        "run": run or f"alt{cfg.alt:g}m_x{cfg.n_drones}", "detector": detector_name, "seed": cfg.seed,
        "alt": cfg.alt, "footprint_m": list(footprint_m(cfg.alt, cfg.cam)),
        "world": {"w": w, "h": h, "classes": _canon_classes(world.classes), "image": "data/world.jpg"},
        "frames": frames,
        "map": [{"cls": p["cls"], "e": round(p["e"], 3), "n": round(p["n"], 3),
                 "score": round(p["score"], 3), "n_views": p["n_views"]} for p in pred],
        "gt": [{"id": o["id"], "cls": o["cls"], "e": round(o["e"], 3), "n": round(o["n"], 3),
                "size_m": round(o["size_m"], 3)} for o in world.objects],
        "match": {"tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                  "precision": m["tp"] / max(len(pred), 1), "recall": m["tp"] / max(n_gt, 1)},
        "survey": survey,
    }


def save_world_jpg(raster, path: Path, max_side: int = 4096) -> None:
    h, w = raster.shape[:2]
    k = max_side / max(h, w)
    if k < 1:
        raster = cv2.resize(raster, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), raster, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_world_args(ap)
    ap.add_argument("--alt", type=float, default=5.0)
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--mock", action="store_true", help="ground-truth mock detector instead of the model")
    ap.add_argument("--out", default=str(OUT))
    ap.set_defaults(images=str(DEFAULT_IMAGES), coco=str(DEFAULT_IMAGES / "_annotations.coco.json"),
                    detector="ultralytics", weights=str(DEFAULT_WEIGHTS))
    a = ap.parse_args(argv)
    if a.mock:
        a.detector = "mock"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    world = load_world_from_args(a)
    cfg = MissionConfig(alt=a.alt, seed=a.seed)
    det = make_detector(a, world, cfg, a.seed)
    name = ("ultralytics " + Path(a.weights).parent.name) if a.detector == "ultralytics" else \
        f"mock ground-truth recall {a.recall:g}"
    mission = build_mission(world, cfg, det, a.radius, detector_name=name)
    (out / "mission.json").write_text(json.dumps(mission), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(build_results(ROOT / "results")), encoding="utf-8")
    save_world_jpg(world.raster, out / "world.jpg")
    m = mission["match"]
    print(f"{mission['run']} [{name}]: frames {len(mission['frames'])}, GT {len(mission['gt'])}, "
          f"map {len(mission['map'])}, TP {m['tp']} FP {m['fp']} FN {m['fn']}")


if __name__ == "__main__":
    main()

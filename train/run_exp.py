"""Train one ablation row with one seed, evaluate it, write results/<exp>_s<seed>.json (the P6 agent's contract).

    python train/run_exp.py --exp R0_baseline --seed 0 [--epochs 40] [--data-root D:/datasets/tunmed]

Config = train/configs/<exp>.yaml: `model`, `data` (yaml file name under --data-root), `train` (Ultralytics overrides).
Everything not in the config stays at the Ultralytics default, identical for all rows (same epochs, imgsz 640,
batch, optimizer), so each row differs from the previous one only by its contribution.
Metrics (percent): Ultralytics val on the test split (same protocol as the dataset's published benchmark), on valid
(model selection), and pycocotools segm mAP + mIoU on native-resolution masks (eval/evaluate.py, the P4 protocol).
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def ul_metrics(r) -> dict:
    return {"mask_map50_95": 100 * float(r.seg.map), "mask_map50": 100 * float(r.seg.map50),
            "box_map50_95": 100 * float(r.box.map), "box_map50": 100 * float(r.box.map50),
            "mask_per_class": {NAMES[i]: 100 * float(v) for i, v in enumerate(r.seg.maps)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)  # 15 GB RAM laptop: 6 Windows workers ran out of memory
    ap.add_argument("--device", default="0")
    ap.add_argument("--data-root", default="D:/datasets/tunmed")
    ap.add_argument("--project", default="D:/datasets/tunmed/runs")
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--no-coco", action="store_true", help="skip the pycocotools/mIoU pass")
    a = ap.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO

    cfg = yaml.safe_load((REPO / "train" / "configs" / f"{a.exp}.yaml").read_text())
    data = str(Path(a.data_root) / cfg["data"])
    overrides = dict(cfg.get("train") or {})
    name = f"{a.exp}_s{a.seed}"
    t0 = time.time()
    run_dir = Path(a.project) / name
    csv_file = run_dir / "results.csv"
    done = csv_file.exists() and len(csv_file.read_text().strip().splitlines()) - 1 >= a.epochs
    if done:  # training finished earlier (e.g. a later evaluation step crashed): evaluate only
        print(f"{name}: training already complete, evaluating {run_dir / 'weights' / 'best.pt'}")
    else:
        model = YOLO(cfg["model"])
        model.train(data=data, epochs=a.epochs, imgsz=640, batch=a.batch, workers=a.workers, device=a.device,
                    seed=a.seed, deterministic=True, project=a.project, name=name, exist_ok=True, plots=True,
                    **overrides)
    train_s = time.time() - t0
    best = Path(a.project) / name / "weights" / "best.pt"

    m = YOLO(str(best))
    test = ul_metrics(m.val(data=data, split="test", imgsz=640, batch=a.batch, device=a.device, plots=False,
                            project=a.project, name=f"{name}_test", exist_ok=True))
    val = ul_metrics(m.val(data=data, split="val", imgsz=640, batch=a.batch, device=a.device, plots=False,
                           project=a.project, name=f"{name}_val", exist_ok=True))
    metrics = {**test, "val_mask_map50_95": val["mask_map50_95"], "val_mask_map50": val["mask_map50"]}

    if not a.no_coco:
        from eval.evaluate import run as coco_run
        dcfg = yaml.safe_load(Path(data).read_text())
        c = coco_run(str(best), Path(dcfg["path"]) / dcfg["test"], Path(a.project) / name / "coco", miou_threshold=0.45,
                     device=a.device)
        metrics.update({"coco_mask_map50_95": 100 * c["segm_mAP50_95"], "coco_mask_map50": 100 * c["segm_mAP50"],
                        "miou": 100 * c["miou"], "miou_by_threshold": c["miou_by_threshold"],
                        "coco_mask_per_class": c["segm_per_class"]})

    out = {"exp": a.exp, "seed": a.seed, "metrics": metrics, "weights": str(best), "train_time_s": round(train_s),
           "params": {"model": cfg["model"], "data": cfg["data"], "epochs": a.epochs, "imgsz": 640,
                      "batch": a.batch, **overrides},
           "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                        "python": platform.python_version(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
           "git": git_hash()}
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()

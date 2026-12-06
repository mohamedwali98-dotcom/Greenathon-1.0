"""
train_family1_yolo11_seg.py
Phase 2 — Family 1 (One-Stage Anchor-Free Prototype CNN + NMS: YOLO11-seg)
Trains, ablates, and evaluates YOLO11-seg presets on dataset_yolo_seg_5D,
logging overall & per-class (7 classes) Box/Mask metrics on BOTH valid and unseen test,
plus inference latency (ms/img), FPS, parameters, and multi-seed mean +/- std.

Usage examples:
  1) Quick sanity + Stage 1 Baseline (yolo11n-seg, seed 42):
     python train/train_family1_yolo11_seg.py --presets baseline --seeds 42 --epochs 80

  2) Run Stage 2 controlled ablations (baseline vs cls_boost vs mask_hq vs yolo11s):
     python train/train_family1_yolo11_seg.py --presets baseline cls_boost mask_hq yolo11s --seeds 42 --epochs 80

  3) Run Stage 3 multi-seed lock on your winning preset (e.g., yolo11s_tuned):
     python train/train_family1_yolo11_seg.py --presets yolo11s_tuned --seeds 42 123 2026 --epochs 100

  4) Optional: Sweep conf/iou thresholds on VALID for a trained checkpoint:
     python train/train_family1_yolo11_seg.py --sweep_weights ./train/runs_family1/F1_yolo11s_tuned_s42/weights/best.pt
"""

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# 1. Family 1 Controlled Experiment Presets (All Non-Foundation, ImageNet/COCO)
# ---------------------------------------------------------------------------
BASE_UAV_ARGS = {
    "imgsz": 640,
    "patience": 25,
    "cos_lr": True,
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    # Loss weights
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    # Segmentation mask settings
    "overlap_mask": True,
    "mask_ratio": 4,
    # Nadir UAV augmentations (anti-overfitting on repeated solo canvases)
    "mosaic": 1.0,
    "close_mosaic": 10,
    "mixup": 0.0,
    "copy_paste": 0.0,  # Keep 0.0: 5D already applied offline substrate-matched copy-paste
    "flipud": 0.5,
    "fliplr": 0.5,
    "degrees": 15.0,
    "translate": 0.1,
    "scale": 0.5,
    "hsv_h": 0.01,      # Keep hue jitter tight so Cardboard/Wood/Plastic colors stay distinct
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "amp": True,
    "deterministic": True,
    "plots": True,
}

PRESETS = {
    # Stage 1: Clean baseline
    "baseline": {
        "model": "train/weights/yolo11n-seg.pt",
        "desc": "YOLO11n-seg clean UAV baseline (default cls=0.5, mask_ratio=4)",
        "overrides": {},
    },
    # Stage 2A: Stronger 7-class classification loss + regularization
    "cls_boost": {
        "model": "train/weights/yolo11n-seg.pt",
        "desc": "YOLO11n-seg w/ cls=1.0, weight_decay=0.001, mixup=0.05 (targets class confusion)",
        "overrides": {
            "cls": 1.0,
            "weight_decay": 0.001,
            "mixup": 0.05,
        },
    },
    # Stage 2B: Higher-res independent instance masks (targets polytrash overlap & tiny litter)
    "mask_hq": {
        "model": "train/weights/yolo11n-seg.pt",
        "desc": "YOLO11n-seg w/ overlap_mask=False, mask_ratio=2, cls=0.8 (sharper polytrash masks)",
        "overrides": {
            "cls": 0.8,
            "overlap_mask": False,
            "mask_ratio": 2,
            "weight_decay": 0.001,
        },
    },
    # Stage 2C: Capacity upgrade (Small backbone for fine material texture separation)
    "yolo11s": {
        "model": "yolo11s-seg.pt",
        "desc": "YOLO11s-seg capacity upgrade w/ clean UAV defaults",
        "overrides": {},
    },
    # Combined best candidate (Small backbone + cls boost + high-res independent masks)
    "yolo11s_tuned": {
        "model": "yolo11s-seg.pt",
        "desc": "YOLO11s-seg + cls=1.0 + overlap_mask=False + mask_ratio=2 + wd=0.001",
        "overrides": {
            "cls": 1.0,
            "overlap_mask": False,
            "mask_ratio": 2,
            "weight_decay": 0.001,
            "mixup": 0.05,
        },
    },
}


# ---------------------------------------------------------------------------
# 2. Metric Extraction & Evaluation Helper (Valid & Unseen Test)
# ---------------------------------------------------------------------------
def safe_f1(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 1e-9 else 0.0


def evaluate_split(model: YOLO, data_yaml: Path, split: str, imgsz: int, batch: int, device: str,
                   conf: float = 0.001, iou: float = 0.65) -> dict:
    """Evaluates checkpoint on a given split ('val' or 'test') and extracts overall + per-class metrics."""
    res = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        conf=conf,
        iou=iou,
        plots=True,
        verbose=False,
    )

    names = res.names  # {0: 'Cardboar', ...}
    cls_names = [names[i] for i in sorted(names.keys())]

    # Overall Box & Mask metrics
    box_p = float(getattr(res.box, "mp", 0.0))
    box_r = float(getattr(res.box, "mr", 0.0))
    box_map50 = float(getattr(res.box, "map50", 0.0))
    box_map = float(getattr(res.box, "map", 0.0))

    seg_p = float(getattr(res.seg, "mp", 0.0))
    seg_r = float(getattr(res.seg, "mr", 0.0))
    seg_map50 = float(getattr(res.seg, "map50", 0.0))
    seg_map = float(getattr(res.seg, "map", 0.0))

    # Per-class Mask mAP50 and mAP50-95 (defensive across Ultralytics minor versions)
    seg_maps_all = list(getattr(res.seg, "maps", []))
    seg_ap50_all = list(getattr(res.seg, "ap50", []))
    per_class_map50_95 = {}
    per_class_map50 = {}
    for idx, cname in enumerate(cls_names):
        if idx < len(seg_maps_all):
            per_class_map50_95[cname] = round(float(seg_maps_all[idx]), 4)
        if idx < len(seg_ap50_all):
            per_class_map50[cname] = round(float(seg_ap50_all[idx]), 4)

    # Speed breakdown (ms / image)
    speed = getattr(res, "speed", {}) or {}
    infer_ms = float(speed.get("inference", 0.0))
    total_ms = float(speed.get("preprocess", 0.0)) + infer_ms + float(speed.get("postprocess", 0.0))
    fps = (1000.0 / total_ms) if total_ms > 0 else 0.0

    weakest_cls = min(per_class_map50_95, key=per_class_map50_95.get) if per_class_map50_95 else "N/A"
    weakest_val = per_class_map50_95.get(weakest_cls, 0.0)

    return {
        "split": split,
        "box_P": round(box_p, 4),
        "box_R": round(box_r, 4),
        "box_F1": round(safe_f1(box_p, box_r), 4),
        "box_mAP50": round(box_map50, 4),
        "box_mAP50_95": round(box_map, 4),
        "mask_P": round(seg_p, 4),
        "mask_R": round(seg_r, 4),
        "mask_F1": round(safe_f1(seg_p, seg_r), 4),
        "mask_mAP50": round(seg_map50, 4),
        "mask_mAP50_95": round(seg_map, 4),
        "weakest_class": weakest_cls,
        "weakest_mask_mAP50_95": round(weakest_val, 4),
        "per_class_mask_mAP50": per_class_map50,
        "per_class_mask_mAP50_95": per_class_map50_95,
        "infer_ms": round(infer_ms, 2),
        "total_ms": round(total_ms, 2),
        "fps": round(fps, 1),
    }


def get_model_complexity(model: YOLO) -> dict:
    try:
        n_params = sum(p.numel() for p in model.model.parameters())
        return {"params_M": round(n_params / 1e6, 2)}
    except Exception:
        return {"params_M": 0.0}


# ---------------------------------------------------------------------------
# 3. Post-Training Inference Threshold Sweep (Strictly on VALID!)
# ---------------------------------------------------------------------------
def sweep_thresholds_on_valid(weights_path: Path, data_yaml: Path, imgsz: int, batch: int, device: str):
    print(f"\n[Threshold Sweep on VALID] Loading {weights_path}...")
    model = YOLO(str(weights_path))
    best = None
    print("\n| conf | iou | Mask P | Mask R | Mask F1 | Mask mAP50 | Mask mAP50-95 |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for conf in (0.15, 0.20, 0.25, 0.30, 0.35):
        for iou in (0.50, 0.60, 0.70):
            m = evaluate_split(model, data_yaml, "val", imgsz, batch, device, conf=conf, iou=iou)
            print(f"| {conf:.2f} | {iou:.2f} | {m['mask_P']:.4f} | {m['mask_R']:.4f} | "
                  f"{m['mask_F1']:.4f} | {m['mask_mAP50']:.4f} | {m['mask_mAP50_95']:.4f} |")
            if best is None or m["mask_F1"] > best[0]:
                best = (m["mask_F1"], conf, iou, m)
    print(f"\nBest VALID Macro-F1: {best[0]:.4f} at conf={best[1]:.2f}, iou={best[2]:.2f}")
    print("Now evaluating those frozen thresholds ONCE on unseen TEST:")
    test_m = evaluate_split(model, data_yaml, "test", imgsz, batch, device, conf=best[1], iou=best[2])
    print(json.dumps(test_m, indent=2))


# ---------------------------------------------------------------------------
# 4. Markdown Leaderboard Generator (Individual Runs + Multi-Seed Mean +/- Std)
# ---------------------------------------------------------------------------
def write_leaderboard(records: list[dict], out_dir: Path):
    if not records:
        return
    cls_names = list(records[0]["test"]["per_class_mask_mAP50_95"].keys())

    lines = [
        "# Phase 2 — Family 1 (YOLO11-seg) Benchmark Leaderboard",
        "",
        "## 1. Per-Run Results (VALID vs. Unseen TEST)",
        "",
        "| Run | Model | Params | Val Mask mAP50-95 | Test Mask mAP50 | **Test Mask mAP50-95** | Test Box mAP50-95 | Test Mask F1 | Weakest Class | FPS | Train (min) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for r in records:
        v, t = r["valid"], r["test"]
        lines.append(
            f"| {r['run_name']} | {r['model_name']} | {r['params_M']:.2f}M | {v['mask_mAP50_95']:.4f} | "
            f"{t['mask_mAP50']:.4f} | **{t['mask_mAP50_95']:.4f}** | {t['box_mAP50_95']:.4f} | "
            f"{t['mask_F1']:.4f} | {t['weakest_class']} ({t['weakest_mask_mAP50_95']:.3f}) | "
            f"{t['fps']:.1f} | {r['train_min']:.1f} |"
        )

    # Per-class Test Mask mAP50-95 table
    lines += [
        "",
        "## 2. Per-Class Unseen TEST Mask mAP@50-95 (All 7 Classes)",
        "",
        "| Run | " + " | ".join(cls_names) + " |",
        "| :--- | " + " | ".join([":---:"] * len(cls_names)) + " |",
    ]
    for r in records:
        pc = r["test"]["per_class_mask_mAP50_95"]
        vals = " | ".join(f"{pc.get(c, 0.0):.4f}" for c in cls_names)
        lines.append(f"| {r['run_name']} | {vals} |")

    # Multi-seed aggregation (Mean +/- Std) per preset
    by_preset = defaultdict(list)
    for r in records:
        by_preset[r["preset"]].append(r)

    if any(len(v) > 1 for v in by_preset.values()):
        lines += [
            "",
            "## 3. Multi-Seed Aggregation (Mean ± Std on Unseen TEST)",
            "",
            "| Preset | Seeds | Test Mask mAP50 | **Test Mask mAP50-95** | Test Mask F1 | Test Box mAP50-95 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for pname, rlist in by_preset.items():
            def ms(key):
                arr = np.array([x["test"][key] for x in rlist], dtype=np.float64)
                return f"{arr.mean():.4f} ± {arr.std(ddof=1) if len(arr) > 1 else 0.0:.4f}"
            seeds_str = ",".join(str(x["seed"]) for x in rlist)
            lines.append(
                f"| {pname} | {seeds_str} | {ms('mask_mAP50')} | **{ms('mask_mAP50_95')}** | "
                f"{ms('mask_F1')} | {ms('box_mAP50_95')} |"
            )

    md_text = "\n".join(lines) + "\n"
    (out_dir / "family1_leaderboard.md").write_text(md_text, encoding="utf-8")
    (out_dir / "family1_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("\n" + md_text)


# ---------------------------------------------------------------------------
# 5. Main Training Runner
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Family 1 (YOLO11-seg) Training & Ablation Suite")
    parser.add_argument("--data", type=Path, default=Path("./data/balanced_dataset/dataset_yolo_seg_5D/data.yaml"))
    parser.add_argument("--presets", nargs="+", choices=list(PRESETS.keys()), default=["baseline"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16, help="Use -1 for Ultralytics auto-batch (60% VRAM)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4, help="Keep 2-4 on Windows to prevent RAM spikes")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", type=Path, default=Path("./train/runs_family1"))
    parser.add_argument("--sweep_weights", type=Path, default=None, help="Run VALID conf/iou sweep on a checkpoint")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data.resolve()}")

    print(f"[Env] CUDA={torch.cuda.is_available()} | Device={args.device} | "
          f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    if args.sweep_weights:
        sweep_thresholds_on_valid(args.sweep_weights, args.data, args.imgsz, args.batch, args.device)
        return

    args.project.mkdir(parents=True, exist_ok=True)
    results_json = args.project / "family1_results.json"
    records = json.loads(results_json.read_text(encoding="utf-8")) if results_json.exists() else []

    for preset_name in args.presets:
        cfg = PRESETS[preset_name]
        for seed in args.seeds:
            run_name = f"F1_{preset_name}_s{seed}"
            print(f"\n{'=' * 72}")
            print(f"[START] {run_name} | {cfg['desc']} | seed={seed} | epochs={args.epochs}")
            print(f"{'=' * 72}")

            train_kwargs = {
                **BASE_UAV_ARGS,
                **cfg["overrides"],
                "data": str(args.data.resolve()),
                "epochs": args.epochs,
                "batch": args.batch,
                "imgsz": args.imgsz,
                "workers": args.workers,
                "device": args.device,
                "seed": seed,
                "project": str(args.project.resolve()),
                "name": run_name,
                "exist_ok": True,
            }

            t0 = time.time()
            model = YOLO(cfg["model"])
            model.train(**train_kwargs)
            train_min = (time.time() - t0) / 60.0

            best_pt = args.project / run_name / "weights" / "best.pt"
            best_model = YOLO(str(best_pt))
            complexity = get_model_complexity(best_model)

            print(f"[Eval] Scoring {run_name} on VALID and locked unseen TEST...")
            val_metrics = evaluate_split(best_model, args.data, "val", args.imgsz, args.batch, args.device)
            test_metrics = evaluate_split(best_model, args.data, "test", args.imgsz, args.batch, args.device)

            rec = {
                "run_name": run_name,
                "preset": preset_name,
                "model_name": cfg["model"],
                "seed": seed,
                "epochs": args.epochs,
                "imgsz": args.imgsz,
                "params_M": complexity["params_M"],
                "train_min": round(train_min, 2),
                "train_kwargs": {k: v for k, v in train_kwargs.items() if k not in ("data", "project")},
                "best_weights": str(best_pt.resolve()),
                "valid": val_metrics,
                "test": test_metrics,
            }
            # Replace if re-running same run_name, else append
            records = [r for r in records if r["run_name"] != run_name] + [rec]
            write_leaderboard(records, args.project)

            # Free GPU VRAM cleanly before next run
            del model, best_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
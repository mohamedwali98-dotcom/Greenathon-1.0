"""
train_family2_yolo26_seg.py
Phase 2 — Family 2 (End-to-End NMS-Free Real-Time CNN: YOLO26-seg)
Trains YOLO26-seg on dataset_yolo_seg_5D, evaluates BOTH:
  - End-to-End NMS-Free one-to-one head (nms=False)  [True Family 2 edge mode]
  - Dual-head one-to-many + NMS mode   (default)     [Peak accuracy comparison]
on VALID and unseen TEST, then generates a head-to-head Family 2 vs Family 1 report.

Usage:
  1) Fastest apples-to-apples match to F1_baseline_s42 (~40-45 min on RTX 4050):
     python train/train_family2_yolo26_seg.py --preset nano_fast --epochs 50 --device 0

  2) Tuned Nano targeting Other/Fabrics & Wood mask boundary (~65-75 min):
     python train/train_family2_yolo26_seg.py --preset nano_tuned --epochs 70 --device 0

  3) Higher-capacity Small model (~95-110 min, batch=8 for 6 GB VRAM):
     python train/train_family2_yolo26_seg.py --preset small_hq --epochs 70 --device 0
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# 1. Family 2 Presets (Tuned for 6 GB RTX 4050 + Nadir UAV 5D Dataset)
# ---------------------------------------------------------------------------
BASE_UAV_ARGS = {
    "imgsz": 640,
    "patience": 25,
    "cos_lr": True,
    "optimizer": "MuSGD",  # Native YOLO26 hybrid Muon + SGD optimizer
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "overlap_mask": True,
    "mask_ratio": 4,
    # Nadir UAV augmentations (prevents solo-canvas overfitting on 5D)
    "mosaic": 1.0,
    "close_mosaic": 10,
    "mixup": 0.0,
    "copy_paste": 0.0,  # Keep 0.0: offline substrate copy-paste already applied in 5D
    "flipud": 0.5,
    "fliplr": 0.5,
    "degrees": 15.0,
    "translate": 0.1,
    "scale": 0.5,
    "hsv_h": 0.01,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "amp": True,
    "deterministic": True,
    "plots": True,
}

PRESETS = {
    "nano_fast": {
        "model": "yolo26n-seg.pt",
        "batch": 16,
        "desc": "YOLO26n-seg fast baseline (2.7M params, 9.3 GFLOPs, apples-to-apples vs YOLO11n-seg)",
        "overrides": {},
    },
    "nano_tuned": {
        "model": "yolo26n-seg.pt",
        "batch": 8,  # Safe for 6 GB VRAM when mask_ratio=2 & overlap_mask=False
        "desc": "YOLO26n-seg + cls=1.0 + mask_ratio=2 + overlap_mask=False + wd=0.001 (sharper masks)",
        "overrides": {
            "cls": 1.0,
            "overlap_mask": False,
            "mask_ratio": 2,
            "weight_decay": 0.001,
            "mixup": 0.05,
        },
    },
    "small_hq": {
        "model": "yolo26s-seg.pt",
        "batch": 8,
        "desc": "YOLO26s-seg (10.4M params) + cls=1.0 + mask_ratio=2 + overlap_mask=False",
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
# 2. Evaluation Helper (Loads Fresh Checkpoint per Mode to Preserve Both Heads)
# ---------------------------------------------------------------------------
def safe_f1(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 1e-9 else 0.0


def evaluate_checkpoint(
    weights_path: Path,
    data_yaml: Path,
    split: str,
    imgsz: int,
    batch: int,
    device: str,
    nms_free: bool,
) -> dict:
    """Loads a fresh model instance so head fusion does not strip the alternate branch."""
    model = YOLO(str(weights_path))
    n_params = sum(p.numel() for p in model.model.parameters())
    weight_mb = weights_path.stat().st_size / (1024 * 1024)

    val_kwargs = {
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "plots": (split == "test" and nms_free),
        "verbose": False,
    }
    if nms_free:
        val_kwargs["nms"] = False  # Activates YOLO26 native one-to-one NMS-free head

    res = model.val(**val_kwargs)
    names = res.names
    cls_names = [names[i] for i in sorted(names.keys())]

    seg_maps = list(getattr(res.seg, "maps", []))
    per_cls = {c: round(float(seg_maps[i]), 4) for i, c in enumerate(cls_names) if i < len(seg_maps)}

    sp = getattr(res, "speed", {}) or {}
    infer_ms = float(sp.get("inference", 0.0))
    post_ms = float(sp.get("postprocess", 0.0))
    total_ms = float(sp.get("preprocess", 0.0)) + infer_ms + post_ms
    fps = (1000.0 / total_ms) if total_ms > 0 else 0.0

    seg_p, seg_r = float(res.seg.mp), float(res.seg.mr)
    weakest_cls = min(per_cls, key=per_cls.get) if per_cls else "N/A"

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "split": split,
        "mode": "NMS-Free (one-to-one)" if nms_free else "Standard (one-to-many+NMS)",
        "params_M": round(n_params / 1e6, 2),
        "weight_MB": round(weight_mb, 2),
        "box_mAP50": round(float(res.box.map50), 4),
        "box_mAP50_95": round(float(res.box.map), 4),
        "mask_P": round(seg_p, 4),
        "mask_R": round(seg_r, 4),
        "mask_F1": round(safe_f1(seg_p, seg_r), 4),
        "mask_mAP50": round(float(res.seg.map50), 4),
        "mask_mAP50_95": round(float(res.seg.map), 4),
        "weakest_class": weakest_cls,
        "weakest_mask_mAP50_95": per_cls.get(weakest_cls, 0.0),
        "per_class_mask_mAP50_95": per_cls,
        "infer_ms": round(infer_ms, 2),
        "post_ms": round(post_ms, 2),
        "total_ms": round(total_ms, 2),
        "fps": round(fps, 1),
    }


# ---------------------------------------------------------------------------
# 3. Family 2 vs Family 1 Head-to-Head Report
# ---------------------------------------------------------------------------
def write_comparison_report(f2_records: list[dict], f1_json: Path, out_dir: Path):
    f1_records = json.loads(f1_json.read_text(encoding="utf-8")) if f1_json.exists() else []
    cls_names = list(f2_records[0]["test_e2e"]["per_class_mask_mAP50_95"].keys())

    lines = [
        "# Phase 2 — Family 2 (YOLO26-seg NMS-Free) vs. Family 1 (YOLO11-seg)",
        "",
        "## 1. Overall Leaderboard (VALID vs. Unseen TEST)",
        "",
        "| Family / Run | Model | Head Mode | Params | Val Mask mAP50-95 | Test Mask mAP50 | **Test Mask mAP50-95** | Test Box mAP50-95 | Test Mask F1 | Infer+Post (ms) | FPS | Train (min) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in f1_records:
        v, t = r["valid"], r["test"]
        lines.append(
            f"| F1: {r['run_name']} | {r['model_name']} | Anchor-Free + NMS | {r['params_M']:.2f}M | "
            f"{v['mask_mAP50_95']:.4f} | {t['mask_mAP50']:.4f} | **{t['mask_mAP50_95']:.4f}** | "
            f"{t['box_mAP50_95']:.4f} | {t['mask_F1']:.4f} | {t['total_ms']:.2f} | {t['fps']:.1f} | {r['train_min']:.1f} |"
        )

    for r in f2_records:
        for tag, vk, tk in (("e2e", "valid_e2e", "test_e2e"), ("o2m", "valid_o2m", "test_o2m")):
            v, t = r[vk], r[tk]
            lines.append(
                f"| F2: {r['run_name']} ({tag}) | {r['model_name']} | {t['mode']} | {t['params_M']:.2f}M | "
                f"{v['mask_mAP50_95']:.4f} | {t['mask_mAP50']:.4f} | **{t['mask_mAP50_95']:.4f}** | "
                f"{t['box_mAP50_95']:.4f} | {t['mask_F1']:.4f} | {t['infer_ms'] + t['post_ms']:.2f} | "
                f"{t['fps']:.1f} | {r['train_min']:.1f} |"
            )

    lines += [
        "",
        "## 2. Per-Class Unseen TEST Mask mAP@50-95 (All 7 Classes)",
        "",
        "| Run | " + " | ".join(cls_names) + " |",
        "| :--- | " + " | ".join([":---:"] * len(cls_names)) + " |",
    ]
    for r in f1_records:
        pc = r["test"]["per_class_mask_mAP50_95"]
        lines.append("| F1: " + r["run_name"] + " | " + " | ".join(f"{pc.get(c, 0.0):.4f}" for c in cls_names) + " |")
    for r in f2_records:
        for tag, tk in (("e2e", "test_e2e"), ("o2m", "test_o2m")):
            pc = r[tk]["per_class_mask_mAP50_95"]
            lines.append(f"| F2: {r['run_name']} ({tag}) | " + " | ".join(f"{pc.get(c, 0.0):.4f}" for c in cls_names) + " |")

    md = "\n".join(lines) + "\n"
    (out_dir / "family2_vs_family1_report.md").write_text(md, encoding="utf-8")
    (out_dir / "family2_results.json").write_text(json.dumps(f2_records, indent=2), encoding="utf-8")
    print("\n" + md)


# ---------------------------------------------------------------------------
# 4. Main Runner
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Family 2 (YOLO26-seg NMS-Free) Training & Evaluation")
    parser.add_argument("--data", type=Path, default=Path("./data/balanced_dataset/dataset_yolo_seg_5D/data.yaml"))
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="nano_fast")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=None, help="Overrides preset batch size if set")
    parser.add_argument("--optimizer", type=str, default="MuSGD", help="MuSGD (native YOLO26), SGD, or AdamW")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", type=Path, default=Path("./train/runs_family2"))
    parser.add_argument("--f1_results", type=Path, default=Path("./train/runs_family1/family1_results.json"))
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data.resolve()}")

    cfg = PRESETS[args.preset]
    batch_sz = args.batch if args.batch is not None else cfg["batch"]
    run_name = f"F2_{args.preset}_s{args.seed}"
    args.project.mkdir(parents=True, exist_ok=True)

    print(f"[Env] CUDA={torch.cuda.is_available()} | Device={args.device} | "
          f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"[START] {run_name} | {cfg['desc']} | epochs={args.epochs} | batch={batch_sz} | opt={args.optimizer}")

    train_kwargs = {
        **BASE_UAV_ARGS,
        **cfg["overrides"],
        "optimizer": args.optimizer,
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "batch": batch_sz,
        "workers": args.workers,
        "device": args.device,
        "seed": args.seed,
        "project": str(args.project.resolve()),
        "name": run_name,
        "exist_ok": True,
    }

    t0 = time.time()
    model = YOLO(cfg["model"])
    model.train(**train_kwargs)
    train_min = (time.time() - t0) / 60.0

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_pt = args.project / run_name / "weights" / "best.pt"
    print(f"[Eval] Scoring {run_name} on VALID & unseen TEST (both NMS-Free e2e & Standard o2m)...")
    val_e2e = evaluate_checkpoint(best_pt, args.data, "val", BASE_UAV_ARGS["imgsz"], batch_sz, args.device, nms_free=True)
    test_e2e = evaluate_checkpoint(best_pt, args.data, "test", BASE_UAV_ARGS["imgsz"], batch_sz, args.device, nms_free=True)
    val_o2m = evaluate_checkpoint(best_pt, args.data, "val", BASE_UAV_ARGS["imgsz"], batch_sz, args.device, nms_free=False)
    test_o2m = evaluate_checkpoint(best_pt, args.data, "test", BASE_UAV_ARGS["imgsz"], batch_sz, args.device, nms_free=False)

    res_json = args.project / "family2_results.json"
    records = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else []
    rec = {
        "run_name": run_name,
        "preset": args.preset,
        "model_name": cfg["model"],
        "seed": args.seed,
        "epochs": args.epochs,
        "optimizer": args.optimizer,
        "train_min": round(train_min, 2),
        "best_weights": str(best_pt.resolve()),
        "valid_e2e": val_e2e,
        "test_e2e": test_e2e,
        "valid_o2m": val_o2m,
        "test_o2m": test_o2m,
    }
    records = [r for r in records if r["run_name"] != run_name] + [rec]
    write_comparison_report(records, args.f1_results, args.project)


if __name__ == "__main__":
    main()
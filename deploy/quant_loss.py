"""Quantization loss table: mask mAP50-95 of FP32 .pt vs TFLite FP16 vs TFLite INT8 (P5, 2 pts).

Usage:
    python deploy/quant_loss.py --data data.yaml --split val --gt data/coco/val.json \
        --fp32 deploy/models/best.pt --fp16 deploy/models/best_fp16.tflite --int8 deploy/models/best_int8.tflite
    -> results/quant_loss.csv  (model, split, mask_map50_95, loss_pt, ultra_mask_map50_95, pred_json)

Mask mAP comes from **M2's pycocotools evaluator in eval/**, not from this file. Boundary
(the only thing this script assumes about eval/):

    --evaluator "eval.evaluate:evaluate"      (default; any "module:function" works)
    fn(gt_json: str, pred_json: str) -> dict  with the mask mAP50-95 under --metric-key
                                              (default "segm_mAP50_95", a 0..1 fraction)

Predictions are COCO-format JSON written by Ultralytics `val(save_json=True)` at 640 for each
model; the GT is the COCO json of the same split (`--gt`). Ultralytics' own mask mAP is stored
next to it as a sanity column only. If eval/ is not there yet the script stops with a clear
message instead of falling back to another metric.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IMGSZ = 640


def load_evaluator(spec: str):
    """Resolve "module:function" (repo root on sys.path so `eval.evaluate` imports)."""
    mod_name, fn_name = spec.split(":")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(
            f"evaluator '{spec}' not importable ({e}). M2's pycocotools evaluator in eval/ must exist "
            f"(see the boundary in deploy/quant_loss.py), or pass --evaluator module:function"
        ) from e
    return getattr(mod, fn_name)


def loss_rows(maps: dict[str, float], split: str) -> list[dict]:
    """Loss in mAP points (x100) relative to the FP32 model."""
    ref = maps["fp32_pt"]
    return [{"model": k, "split": split, "mask_map50_95": v, "loss_pt": (ref - v) * 100} for k, v in maps.items()]


def remap_ids(preds: list, gt: dict) -> list:
    """Ultralytics save_json uses the file stem (int if numeric) as image_id; map it to the GT's integer id."""
    ids = {Path(i["file_name"]).stem: i["id"] for i in gt["images"]}
    return [{**p, "image_id": ids[str(p["image_id"])]} for p in preds]


def predict_json(model_path: str, data_yaml: str, split: str) -> tuple[str, float]:
    """COCO predictions json via Ultralytics val at 640; also returns Ultralytics' mask mAP50-95."""
    from ultralytics import YOLO

    if model_path.endswith(".tflite"):  # our onnx2tf files (deploy/export_phone.py) carry no Ultralytics metadata:
        # the backend's task stays None, so the NHWC mask protos are never transposed, and it re-scales boxes that
        # are already in pixels (export from ONNX keeps pixel xywh). Fix both for these files only.
        from ultralytics.nn.backends.litert import LiteRTBackend

        if not getattr(LiteRTBackend, "_seg_patched", False):
            fwd = LiteRTBackend.forward

            def forward(self, im):
                self.task = self.task or "segment"
                self.denormalize = lambda *args, **kw: None
                return fwd(self, im)

            LiteRTBackend.forward, LiteRTBackend._seg_patched = forward, True
    m = YOLO(model_path, task="segment")
    r = m.val(data=data_yaml, split=split, imgsz=IMGSZ, batch=1, save_json=True, plots=False,
              project=str(REPO / "results" / "raw" / "quant_val"), name=f"{Path(model_path).stem}_{split}",
              exist_ok=True)
    return str(Path(r.save_dir) / "predictions.json"), float(r.seg.map)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--gt", required=True, help="COCO GT json of the same split")
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--evaluator", default="eval.evaluate:evaluate")
    ap.add_argument("--metric-key", default="segm_mAP50_95")
    a = ap.parse_args()

    evaluate = load_evaluator(a.evaluator)  # fail before spending minutes on val runs
    maps, extra = {}, {}
    for name, path in (("fp32_pt", a.fp32), ("tflite_fp16", a.fp16), ("tflite_int8", a.int8)):
        pred, ultra = predict_json(path, a.data, a.split)
        gt = json.loads(Path(a.gt).read_text())
        preds = remap_ids(json.loads(Path(pred).read_text()), gt)
        maps[name] = float(evaluate(gt, preds)[a.metric_key])
        extra[name] = {"ultra_mask_map50_95": ultra, "pred_json": pred}
    rows = [{**r, **extra[r["model"]]} for r in loss_rows(maps, a.split)]

    out = REPO / "results" / "quant_loss.csv"
    exists = out.exists()
    with open(out, "a", newline="") as f:  # append: val rows, then test rows for the final model
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if not exists:
            w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(out)


if __name__ == "__main__":
    main()

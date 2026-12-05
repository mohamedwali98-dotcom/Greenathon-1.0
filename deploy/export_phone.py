"""Export the student model for the phone (TFLite FP16 + INT8) and record its complexity (P5).

Usage:
    python deploy/export_phone.py --weights best.pt --data data.yaml --out deploy/models

Notes:
- The plan asks for `quantize=16` / `quantize=8`. In Ultralytics 8.4.227 neither works for TFLite
  on Windows: `format="tflite"` is an alias of `litert`, which only runs on Linux/macOS and has no
  FP16 option, and `saved_model` refuses any `quantize`. So both files go through Ultralytics' own
  onnx2tf helper (`onnx2saved_model`, the backend of its classic TFLite export), from one ONNX file:
    * FP16 -> onnx2tf `<stem>_float16.tflite`  (FP16 weights, float32 I/O)
    * INT8 -> onnx2tf `<stem>_integer_quant.tflite` (INT8 weights + activations, float32 I/O),
      calibrated on images from the dataset's **train** split only (never val/test).
  Both run as is in TFLite `benchmark_model` and in `YOLO("x.tflite").val()`.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
from ultralytics.utils.export.tensorflow import onnx2saved_model

IMGSZ = 640
CALIB_N = 100  # calibration images (train split); 100 x 640 x 640 x 3 float32 ~ 0.5 GB
REPO = Path(__file__).resolve().parents[1]


def calibration_images(data_yaml: str, n: int = CALIB_N) -> np.ndarray:
    """Up to `n` letterboxed RGB images from the dataset's train split, BHWC float32 in 0..255."""
    data = check_det_dataset(data_yaml)
    train = data["train"] if isinstance(data["train"], list) else [data["train"]]
    files = []
    for t in train:
        t = Path(t)
        if t.is_dir():
            files += sorted(f for f in t.rglob("*") if f.suffix[1:].lower() in IMG_FORMATS)
        else:  # a .txt list of image paths
            files += [Path(x.strip()) for x in t.read_text().splitlines() if x.strip()]
    if not files:
        raise FileNotFoundError(f"no train images found for calibration in {train}")
    lb = LetterBox((IMGSZ, IMGSZ), auto=False)
    ims = [lb(image=cv2.imread(str(f)))[..., ::-1] for f in files[:n]]  # BGR -> RGB
    return np.stack(ims).astype(np.float32)


def _onnx2tflite(onnx: Path, out_name: Path, quantize: int | None, images: np.ndarray | None = None) -> str:
    """Convert with onnx2tf (via Ultralytics' helper), move the wanted .tflite to `out_name`."""
    saved_dir = onnx.with_name(f"{onnx.stem}_saved_model_q{quantize or 16}")
    shutil.rmtree(saved_dir, ignore_errors=True)
    onnx2saved_model(str(onnx), saved_dir, quantize=quantize, images=images)
    suffix = "_integer_quant.tflite" if quantize == 8 else "_float16.tflite"
    found = sorted(saved_dir.rglob(f"*{suffix}"))
    if not found:
        raise FileNotFoundError(f"no *{suffix} in {saved_dir}: {sorted(p.name for p in saved_dir.rglob('*.tflite'))}")
    shutil.move(str(found[0]), out_name)
    shutil.rmtree(saved_dir, ignore_errors=True)
    return str(out_name)


def export_all(weights: str, data_yaml: str, out_dir: str) -> dict[str, str]:
    """Return {"fp32_pt", "tflite_fp16", "tflite_int8"} -> file paths, all inside `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(YOLO(weights).ckpt_path)  # resolves/downloads the weights
    pt = out / src.name
    if src.resolve() != pt.resolve():
        shutil.copy2(src, pt)
    paths = {"fp32_pt": str(pt)}
    onnx = Path(YOLO(str(pt)).export(format="onnx", imgsz=IMGSZ, simplify=True))
    paths["tflite_fp16"] = _onnx2tflite(onnx, out / f"{pt.stem}_fp16.tflite", None)
    paths["tflite_int8"] = _onnx2tflite(onnx, out / f"{pt.stem}_int8.tflite", 8, calibration_images(data_yaml))
    return paths


def model_complexity(weights: str) -> dict:
    """params, GFLOPs at 640 (Ultralytics counts 1 MAC = 2 FLOPs), MACs (= GFLOPs / 2), file size in MB."""
    model = YOLO(weights)
    _, params, _, gflops = model.info(verbose=True, imgsz=IMGSZ)  # verbose=False returns None
    return {
        "params": int(params),
        "gflops": float(gflops),
        "macs_g": float(gflops) / 2,
        "size_mb": Path(model.ckpt_path).stat().st_size / 1e6,
    }


def write_complexity_csv(rows: list[dict], path: Path = REPO / "results" / "model_complexity.csv") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "file", "params", "gflops", "macs_g", "size_mb"])
        w.writeheader()
        w.writerows(rows)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="dataset yaml; its train split calibrates INT8")
    ap.add_argument("--out", default=str(REPO / "deploy" / "models"))
    a = ap.parse_args()
    paths = export_all(a.weights, a.data, a.out)
    c = model_complexity(paths["fp32_pt"])
    rows = [
        {"model": k, "file": p, **c, "size_mb": round(Path(p).stat().st_size / 1e6, 3)}
        for k, p in paths.items()
    ]  # params/FLOPs are the architecture's; size is each file's own
    print(write_complexity_csv(rows))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

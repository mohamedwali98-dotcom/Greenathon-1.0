"""Live model inference + ground truth for the jury dashboard."""
import json
import threading
import traceback
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
MODELS = {"R4_final": "deploy/models/R4_final/best.pt", "rayen_f1": "deploy/models/rayen_f1/best.pt"}
TEST_DIR = ROOT / "data/balanced_dataset/dataset_balanced_5D/test"


def _match(label: str) -> int:
    from sim.litter_map import match_label
    return match_label(label, CLASSES)


def test_images() -> list[str]:
    return sorted(p.name for p in TEST_DIR.glob("*.jpg"))


_coco_cache = None


def _load_coco() -> dict:
    global _coco_cache
    if _coco_cache is None:
        _coco_cache = json.loads((TEST_DIR / "_annotations.coco.json").read_text(encoding="utf-8"))
    return _coco_cache


def gt_for(name: str, coco: dict | None = None) -> list[dict]:
    coco = coco or _load_coco()
    img = next((i for i in coco["images"] if i["file_name"] == name), None)
    if img is None:
        return []
    cats = {c["id"]: _match(c["name"]) for c in coco["categories"]}
    out = []
    for a in coco["annotations"]:
        if a["image_id"] != img["id"] or cats.get(a["category_id"], -1) < 0:
            continue
        cls = cats[a["category_id"]]
        polys = [s for s in (a.get("segmentation") or []) if isinstance(s, list) and len(s) >= 6]
        if not polys:
            x, y, w, h = a["bbox"]
            polys = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        for s in polys:
            out.append({"cls": cls, "name": CLASSES[cls],
                        "poly": [[s[i], s[i + 1]] for i in range(0, len(s) - 1, 2)]})
    return out


class Infer:
    def __init__(self, models: dict | None = None):
        self.paths = models or MODELS
        self.error = None
        self._models = {}
        self.ready = threading.Event()
        self._lock = threading.Lock()

    @property
    def models(self) -> list[str]:
        return list(self.paths)

    def load(self, names=None):
        try:
            from ultralytics import YOLO
            for n in names or self.paths:
                w = ROOT / self.paths[n]
                if not w.is_file():
                    raise FileNotFoundError(f"weights not found: {self.paths[n]}")
                m = YOLO(str(w))
                m.cmap = {k: _match(v) for k, v in m.names.items()}
                self._models[n] = m
                m.predict(np.zeros((640, 640, 3), np.uint8), imgsz=640, conf=0.10, device="cpu", verbose=False)  # warm-up
        except Exception as e:
            traceback.print_exc()
            self.error = f"{type(e).__name__}: {e}"
        self.ready.set()

    def run(self, img: np.ndarray, model: str) -> dict:
        self.ready.wait()
        if self.error:
            raise RuntimeError(self.error)
        m = self._models[model]
        h, w = img.shape[:2]
        with self._lock:
            t0 = time.perf_counter()
            r = m.predict(img, imgsz=640, conf=0.10, device="cpu", verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
        dets = []
        if r.masks is not None:
            for i, poly in enumerate(r.masks.xy):
                cls = m.cmap.get(int(r.boxes.cls[i]), -1)
                if cls < 0 or len(poly) < 3:
                    continue
                dets.append({"cls": cls, "name": CLASSES[cls], "conf": float(r.boxes.conf[i]),
                             "poly": [[float(x), float(y)] for x, y in poly]})
        return {"model": model, "ms": ms, "w": w, "h": h, "dets": dets}

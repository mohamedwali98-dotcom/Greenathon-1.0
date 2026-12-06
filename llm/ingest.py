"""Load drone litter detections (CSV, JSON or COCO predictions + per-image GPS).

The record contract is documented in llm/README.md.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

CLASSES = ("Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood")
_ALIASES = {c.lower(): c for c in CLASSES} | {"cardboar": "Cardboard", "fabric": "Fabrics"}
# Roboflow v1 COCO export: id 0 is the empty parent category "objects".
COCO_CATEGORIES = {i + 1: c for i, c in enumerate(CLASSES)}


@dataclass(frozen=True)
class Detection:
    flight_id: str
    timestamp: datetime
    frame: int
    zone: str
    cls: str
    confidence: float
    lat: float
    lon: float
    area_m2: float
    dist_to_water_m: float | None = None


@dataclass
class IngestResult:
    detections: list[Detection]
    skipped: list[tuple[int, str]]  # (line or record number, reason)


def _num(v):
    return None if v is None or v == "" else float(v)


def _area_m2(r: dict) -> float:
    a = _num(r.get("area_m2"))
    if a is not None:
        return a
    px, gsd = _num(r.get("area_px")), _num(r.get("gsd_cm_px"))
    if px is None or gsd is None:
        raise ValueError("missing area: give area_m2, or area_px and gsd_cm_px")
    return px * gsd**2 / 1e4


def _record(r: dict) -> Detection:
    if "_err" in r:
        raise ValueError(r["_err"])
    for k in ("flight_id", "timestamp", "frame", "zone", "class", "confidence", "lat", "lon"):
        if r.get(k) in (None, ""):
            raise ValueError(f"missing field {k}")
    cls = _ALIASES.get(str(r["class"]).strip().lower())
    if cls is None:
        raise ValueError(f"unknown class {r['class']!r}")
    conf = float(r["confidence"])
    if not 0 <= conf <= 1:
        raise ValueError(f"confidence {conf} outside [0, 1]")
    area = _area_m2(r)
    if area < 0:
        raise ValueError("negative area")
    return Detection(
        flight_id=str(r["flight_id"]), timestamp=datetime.fromisoformat(str(r["timestamp"])),
        frame=int(r["frame"]), zone=str(r["zone"]), cls=cls, confidence=conf,
        lat=float(r["lat"]), lon=float(r["lon"]), area_m2=area,
        dist_to_water_m=_num(r.get("dist_to_water_m")),
    )


def _validate(rows, first_index: int) -> IngestResult:
    res = IngestResult([], [])
    for i, r in enumerate(rows, start=first_index):
        try:
            res.detections.append(_record(r))
        except (ValueError, TypeError) as e:
            res.skipped.append((i, str(e)))
    return res


def _coco_rows(preds, images: Path, categories: dict[int, str]):
    meta = {str(r["image_id"]): r for r in csv.DictReader(open(images, newline="", encoding="utf-8"))}
    rows = []
    for p in preds:
        m = meta.get(str(p["image_id"]))
        if m is None or p.get("category_id") not in categories:
            rows.append({"_err": f"unknown image or category in {p}"})
            continue
        gsd = float(m["gsd_cm_px"])
        area_px = p["area"] if "area" in p else p["bbox"][2] * p["bbox"][3]
        rows.append({**m, "frame": p["image_id"], "class": categories[p["category_id"]],
                     "confidence": p["score"], "area_px": area_px, "gsd_cm_px": gsd})
    return rows


def load_detections(path, images=None, categories=None) -> IngestResult:
    """Read and validate detections. Invalid rows are skipped with a reason; none valid is fatal."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        res = _validate(csv.DictReader(open(path, newline="", encoding="utf-8")), first_index=2)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and "category_id" in data[0]:
            if images is None:
                raise ValueError("COCO predictions need --images (per-image GPS CSV)")
            cats = COCO_CATEGORIES if categories is None else {
                int(k): v for k, v in json.loads(Path(categories).read_text()).items()}
            res = _validate(_coco_rows(data, Path(images), cats), first_index=1)
        else:
            rows = data["detections"] if isinstance(data, dict) else data
            res = _validate(rows, first_index=1)
    if not res.detections:
        raise ValueError(f"no valid detections in {path} ({len(res.skipped)} rows skipped)")
    return res

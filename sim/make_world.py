"""Build the virtual beach: a mosaic of (never-seen) test images anchored at a real GCP.

Each tile keeps its native pixels; `world_gsd` (m/px) says how many metres one pixel covers.
Ground truth = one object per COCO annotation, at its polygon (or bbox) centroid, in local
East/North metres from the anchor, which is the mosaic's top-left (north-west) corner.

    python sim/make_world.py --images <test dir> --coco <test dir>/_annotations.coco.json --out sim/out/world
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Chebba CHE-GCP01 (dataset ground control point)
GCP_LAT, GCP_LON = 35.24100, 11.14150
SYNTH_CLASSES = ["Cardboard", "Fabric", "Glass", "Metal", "Other", "Plastic", "Wood"]


@dataclass
class World:
    raster: np.ndarray            # H x W x 3 BGR uint8, row 0 = north
    gsd: float                    # m/px of the raster
    classes: list[str]
    objects: list[dict] = field(default_factory=list)  # {id, cls, e, n, size_m}
    lat0: float = GCP_LAT
    lon0: float = GCP_LON

    @property
    def size_m(self) -> tuple[float, float]:
        """(east extent, south extent) in metres."""
        return self.raster.shape[1] * self.gsd, self.raster.shape[0] * self.gsd


def _centroid(ann) -> tuple[float, float]:
    seg = ann.get("segmentation")
    if isinstance(seg, list) and seg and len(seg[0]) >= 6:
        pts = np.asarray(seg[0], float).reshape(-1, 2)
        m = cv2.moments(pts.astype(np.float32))
        if abs(m["m00"]) > 1e-9:
            return m["m10"] / m["m00"], m["m01"] / m["m00"]
        return float(pts[:, 0].mean()), float(pts[:, 1].mean())
    x, y, w, h = ann["bbox"]
    return x + w / 2, y + h / 2


def build_world(image_dir, coco_json, cols: int = 8, world_gsd: float = 0.01,
                max_images: int | None = None, lat0: float = GCP_LAT, lon0: float = GCP_LON) -> World:
    image_dir = Path(image_dir)
    coco = json.loads(Path(coco_json).read_text())
    supers = {c.get("supercategory") for c in coco["categories"]}
    cats = sorted((c for c in coco["categories"] if c["name"] not in supers), key=lambda c: c["id"])
    classes = [c["name"] for c in cats]
    cat_to_cls = {c["id"]: i for i, c in enumerate(cats)}

    images = sorted(coco["images"], key=lambda im: im["file_name"])[:max_images]
    tile_w, tile_h = images[0]["width"], images[0]["height"]
    rows = math.ceil(len(images) / cols)
    raster = np.zeros((rows * tile_h, cols * tile_w, 3), np.uint8)
    anns_by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    objects = []
    for k, im in enumerate(images):
        r, c = divmod(k, cols)
        x0, y0 = c * tile_w, r * tile_h
        tile = cv2.imread(str(image_dir / im["file_name"]), cv2.IMREAD_COLOR)
        if tile is None:
            raise FileNotFoundError(image_dir / im["file_name"])
        sx, sy = tile_w / tile.shape[1], tile_h / tile.shape[0]
        if (sx, sy) != (1.0, 1.0):
            tile = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        raster[y0:y0 + tile_h, x0:x0 + tile_w] = tile
        for a in anns_by_img.get(im["id"], []):
            if a["category_id"] not in cat_to_cls:
                continue
            cx, cy = _centroid(a)
            w, h = a["bbox"][2] * sx, a["bbox"][3] * sy
            objects.append({"id": int(a["id"]), "cls": cat_to_cls[a["category_id"]],
                            "e": (x0 + cx * sx) * world_gsd, "n": -(y0 + cy * sy) * world_gsd,
                            "size_m": max(w, h) * world_gsd})
    return World(raster, world_gsd, classes, objects, lat0, lon0)


def save_world(w: World, out) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "world.png"), w.raster)
    meta = {"gsd": w.gsd, "classes": w.classes, "objects": w.objects, "lat0": w.lat0, "lon0": w.lon0}
    (out / "world.json").write_text(json.dumps(meta, indent=1))


def load_world(path) -> World:
    path = Path(path)
    meta = json.loads((path / "world.json").read_text())
    raster = cv2.imread(str(path / "world.png"), cv2.IMREAD_COLOR)
    return World(raster, meta["gsd"], meta["classes"], meta["objects"], meta["lat0"], meta["lon0"])


def write_synthetic_dataset(out, n_images: int = 32, size: int = 640, seed: int = 0,
                            max_objects: int = 5) -> tuple[Path, Path]:
    """Sand-coloured tiles with coloured blobs, one colour per class, plus a COCO JSON.
    Stand-in for the real test split (which lives outside git, in Rayen's data/)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    palette = [(40, 90, 160), (180, 60, 160), (90, 200, 90), (160, 160, 160), (30, 30, 200),
               (220, 120, 30), (20, 60, 100)]
    cats = [{"id": 0, "name": "litter", "supercategory": "none"}] + [
        {"id": i + 1, "name": n, "supercategory": "litter"} for i, n in enumerate(SYNTH_CLASSES)]
    images, anns = [], []
    for i in range(n_images):
        im = np.clip(rng.normal((150, 190, 215), 12, (size, size, 3)), 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(0, max_objects + 1))):
            cls = int(rng.integers(0, len(SYNTH_CLASSES)))
            s = int(rng.integers(size // 40, size // 14))
            x, y = (int(v) for v in rng.integers(s, size - 2 * s, 2))
            cv2.rectangle(im, (x, y), (x + s, y + s), palette[cls], -1)
            poly = [x, y, x + s, y, x + s, y + s, x, y + s]
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cls + 1,
                         "bbox": [x, y, s, s], "segmentation": [poly], "area": s * s, "iscrowd": 0})
        name = f"synth_{i:04d}.jpg"
        cv2.imwrite(str(out / name), im)
        images.append({"id": i, "file_name": name, "width": size, "height": size})
    coco_path = out / "_annotations.coco.json"
    coco_path.write_text(json.dumps({"images": images, "categories": cats, "annotations": anns}))
    return out, coco_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of test images")
    ap.add_argument("--coco", required=True, help="COCO JSON for those images")
    ap.add_argument("--out", default="sim/out/world")
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--max-images", type=int, default=32)
    ap.add_argument("--world-gsd", type=float, default=0.01, help="m/px of the source tiles")
    a = ap.parse_args()
    w = build_world(a.images, a.coco, a.cols, a.world_gsd, a.max_images)
    save_world(w, a.out)
    print(f"world {w.size_m[0]:.1f} x {w.size_m[1]:.1f} m, {len(w.objects)} objects -> {a.out}")


if __name__ == "__main__":
    main()

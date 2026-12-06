"""P3 foundation-model contribution: SAM 2.1 pseudo-annotation + copy-paste of rare-class litter (and P1 mask QA).

    python fm/sam_copypaste.py --data D:/datasets/rayen5d.yaml [--n-synth 1500] [--per-class 300]

1. Mask audit (P1 visual quality check + gate): every sampled train instance is re-segmented by SAM 2.1 from its box
   prompt; IoU(SAM mask, human polygon) is logged to results/fm_sam_iou.csv.
2. Pseudo-annotation: instances whose SAM mask agrees with the polygon (IoU >= --gate) are cut out along the SAM
   mask (pixel-accurate boundary instead of a hand-drawn polygon) into a cut-out bank.
3. Copy-paste: --n-synth new training images = a random train image + 1-3 cut-outs, rare classes drawn more often
   (probability ~ 1 / class frequency), random 90-degree rotation / flip (nadir view has no "up") and 0.85-1.15
   scale, placed where they overlap no existing object, alpha-blended with a 1-px feathered edge. Labels of the pasted
   objects are the SAM mask contours. Zero inference cost: only the training set changes.
Writes <yaml dir>/<name>_fmcp/{bank,images/train,labels/train}, <name>_fm_train.txt and <name>_fm.yaml next to the yaml.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPO = Path(__file__).resolve().parents[1]


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_polys(lbl: Path, w: int, h: int):
    out = []
    for line in (lbl.read_text().splitlines() if lbl.exists() else []):
        v = line.split()
        if len(v) >= 7:
            out.append((int(v[0]), (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.float32)))
    return out


def poly_mask(poly, h, w):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m.astype(bool)


def iou(a, b) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def mask_to_poly(mask) -> np.ndarray | None:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
    return c.astype(np.float32) if len(c) >= 3 else None


def build_bank(train_dir: Path, bank: Path, per_class: int, gate: float, seed: int, sam_model: str):
    from ultralytics import SAM

    sam = SAM(sam_model)
    rng = random.Random(seed)
    imgs = sorted(p for p in (train_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    rng.shuffle(imgs)
    kept, rows = defaultdict(int), []
    want = set(range(len(NAMES)))
    for p in imgs:
        if not want:
            break
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        inst = [(c, poly) for c, poly in read_polys(label_path(p), w, h)
                if c in want]
        if not inst:
            continue
        boxes = [[*poly.min(0), *poly.max(0)] for _, poly in inst]
        res = sam(img, bboxes=boxes, verbose=False)[0]
        if res.masks is None:
            continue
        sam_masks = res.masks.data.cpu().numpy().astype(bool)
        for j, ((c, poly), sm) in enumerate(zip(inst, sam_masks)):
            gm = poly_mask(poly, h, w)
            v = iou(sm, gm)
            ok = v >= gate and c in want
            rows.append({"image": p.name, "class": NAMES[c], "iou": round(v, 4), "kept": int(ok)})
            if not ok:
                continue
            ys, xs = np.where(sm)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            rgba = np.dstack([img[y0:y1, x0:x1], (sm[y0:y1, x0:x1] * 255).astype(np.uint8)])
            d = bank / NAMES[c]
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{p.stem}_{j}.png"), rgba)
            kept[c] += 1
            if kept[c] >= per_class:
                want.discard(c)
    with open(REPO / "results" / "fm_sam_iou.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["image", "class", "iou", "kept"])
        wr.writeheader()
        wr.writerows(rows)
    return dict(kept), rows


def transform(rgba, rng):
    rgba = np.ascontiguousarray(np.rot90(rgba, rng.randrange(4)))
    if rng.random() < 0.5:
        rgba = rgba[:, ::-1]
    s = rng.uniform(0.85, 1.15)
    h, w = rgba.shape[:2]
    return cv2.resize(rgba, (max(2, round(w * s)), max(2, round(h * s))), interpolation=cv2.INTER_LINEAR)


def synthesize(train_dir: Path, bank: Path, out: Path, n: int, seed: int, class_freq: dict[int, float]):
    rng = random.Random(seed)
    cut = {k: sorted((bank / NAMES[k]).glob("*.png")) for k in range(len(NAMES)) if (bank / NAMES[k]).exists()}
    cut = {k: v for k, v in cut.items() if v}
    classes = sorted(cut)
    weights = [1.0 / class_freq[k] for k in classes]
    bases = sorted(p for p in (train_dir).iterdir() if p.suffix.lower() in IMG_EXT)
    out_lbl = out.parent.parent / "labels" / out.name
    out.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    written, pasted = [], defaultdict(int)
    for i in range(n):
        base = rng.choice(bases)
        img = cv2.imread(str(base))
        h, w = img.shape[:2]
        lbl_lines = (label_path(base)).read_text().splitlines()
        occupied = [(*poly.min(0), *poly.max(0)) for _, poly in read_polys(
            label_path(base), w, h)]
        new_lines = []
        for _ in range(rng.choice([1, 2, 3])):
            c = rng.choices(classes, weights)[0]
            rgba = transform(cv2.imread(str(rng.choice(cut[c])), cv2.IMREAD_UNCHANGED), rng)
            ch, cw = rgba.shape[:2]
            if ch >= h or cw >= w:
                continue
            for _try in range(30):
                x, y = rng.randrange(w - cw), rng.randrange(h - ch)
                if all(x + cw < a or x > c2 or y + ch < b or y > d for a, b, c2, d in occupied):
                    break
            else:
                continue
            m = rgba[..., 3] > 127
            alpha = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0)[..., None]
            roi = img[y:y + ch, x:x + cw].astype(np.float32)
            img[y:y + ch, x:x + cw] = (alpha * rgba[..., :3] + (1 - alpha) * roi).astype(np.uint8)
            poly = mask_to_poly(m)
            if poly is None:
                continue
            poly = (poly + [x, y]) / [w, h]
            new_lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in poly.flatten()))
            occupied.append((x, y, x + cw, y + ch))
            pasted[c] += 1
        if not new_lines:
            continue
        name = f"fmcp_{i:05d}_{base.stem}"
        cv2.imwrite(str(out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out_lbl / f"{name}.txt").write_text("\n".join(lbl_lines + new_lines) + "\n")
        written.append(out / f"{name}.jpg")
    return written, dict(pasted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset yaml (balanced base); writes <name>_fm.yaml next to it")
    ap.add_argument("--n-synth", type=int, default=1500)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--gate", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sam", default="fm/weights/sam2.1_t.pt")
    a = ap.parse_args()
    data_yaml = Path(a.data).resolve()
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg["path"])
    train_dir = root / cfg["train"]
    work = data_yaml.parent / f"{data_yaml.stem}_fmcp"
    bank = work / "bank"

    kept, rows = build_bank(train_dir, bank, a.per_class, a.gate, a.seed, a.sam)
    print("SAM audit:", len(rows), "instances, kept per class:", {NAMES[k]: v for k, v in kept.items()},
          "median IoU:", round(float(np.median([r["iou"] for r in rows])), 3))

    counts = np.ones(len(NAMES))
    for lbl in train_dir.parent.parent.joinpath("labels", train_dir.name).glob("*.txt"):
        for line in lbl.read_text().splitlines():
            if len(line.split()) >= 7:
                counts[int(line.split()[0])] += 1
    freq = {k: counts[k] / counts.sum() for k in range(len(NAMES))}
    written, pasted = synthesize(train_dir, bank, work / "images" / "train", a.n_synth, a.seed, freq)
    print("synthetic images:", len(written), "pasted per class:", {NAMES[k]: v for k, v in pasted.items()})

    base_list = sorted(str(p) for p in train_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    lst = data_yaml.parent / f"{data_yaml.stem}_fm_train.txt"
    lst.write_text("\n".join(base_list + [str(p) for p in written]) + "\n")
    cfg["train"] = str(lst)
    (data_yaml.parent / f"{data_yaml.stem}_fm.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    with open(REPO / "results" / "fm_copypaste_stats.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["class", "sam_audited", "sam_kept", "pasted"])
        for k, n in enumerate(NAMES):
            wr.writerow([n, sum(r["class"] == n for r in rows), kept.get(k, 0), pasted.get(k, 0)])


if __name__ == "__main__":
    main()

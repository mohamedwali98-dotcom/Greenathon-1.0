"""P1: dataset statistics + mandatory class balancing (repeat-factor sampling) for TUN-MED-MAR-UAV-LITTER.

    python data/prepare.py --root D:/datasets/tunmed/base2

Writes (outside git, next to the data):  <root>/../lists/train_balanced.txt, <root>/../balanced.yaml
Writes (in the repo):  results/p1_class_stats.csv  (instances / images per class, before and after balancing)

Repeat factor per image (LVIS-style, Gupta et al. 2019): r(img) = max over its classes c of sqrt(f_max / f(c)),
f(c) = share of train images containing c. Plastic (most frequent) keeps r = 1; rare classes are repeated.
Integer repeats use stochastic rounding with a fixed seed. Ultralytics keeps duplicated lines of a .txt list.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter
from pathlib import Path

import yaml

NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPO = Path(__file__).resolve().parents[1]


def label_path(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def read_classes(lbl: Path) -> list[int]:
    if not lbl.exists():
        return []
    out = []
    for line in lbl.read_text().splitlines():
        p = line.split()
        if len(p) >= 7:  # class + at least 3 polygon points
            out.append(int(p[0]))
    return out


def repeat_factors(img_classes: dict[Path, list[int]], nc: int):
    n = len(img_classes)
    f = [sum(1 for c in img_classes.values() if k in c) / n for k in range(nc)]
    f_max = max(f)
    r_c = [math.sqrt(f_max / fk) if fk > 0 else 1.0 for fk in f]
    r_img = {img: max((r_c[k] for k in set(c)), default=1.0) for img, c in img_classes.items()}
    return r_img, f, r_c


def stochastic_round(r: float, rng: random.Random) -> int:
    base = math.floor(r)
    return base + (1 if rng.random() < r - base else 0)


def balanced_list(img_classes, nc, seed=0):
    r_img, f, r_c = repeat_factors(img_classes, nc)
    rng = random.Random(seed)
    lines = []
    for img in sorted(img_classes):
        lines += [img] * stochastic_round(r_img[img], rng)
    return lines, f, r_c


def count(imgs, img_classes, nc):
    inst, ims = Counter(), Counter()
    for img in imgs:
        c = img_classes[img]
        inst.update(c)
        ims.update(set(c))
    return [inst[k] for k in range(nc)], [ims[k] for k in range(nc)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with train/ valid/ test/ (images/ + labels/)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stats", default=str(REPO / "results" / "p1_class_stats.csv"))
    a = ap.parse_args()
    root = Path(a.root).resolve()
    nc = len(NAMES)

    train_imgs = sorted(p for p in (root / "train" / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    img_classes = {p: read_classes(label_path(p)) for p in train_imgs}
    lines, f, r_c = balanced_list(img_classes, nc, a.seed)

    lists = root.parent / "lists"
    lists.mkdir(exist_ok=True)
    (lists / "train_balanced.txt").write_text("\n".join(str(p) for p in lines) + "\n")
    cfg = {"path": str(root), "train": str(lists / "train_balanced.txt"), "val": "valid/images",
           "test": "test/images", "names": dict(enumerate(NAMES))}
    (root.parent / "balanced.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    rows = []
    for split in ("train", "valid", "test"):
        imgs = sorted(p for p in (root / split / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        cls = {p: read_classes(label_path(p)) for p in imgs}
        inst, ims = count(imgs, cls, nc)
        rows += [{"split": split, "class": NAMES[k], "instances": inst[k], "images": ims[k]} for k in range(nc)]
    inst, ims = count(lines, img_classes, nc)
    rows += [{"split": "train_balanced", "class": NAMES[k], "instances": inst[k], "images": ims[k],
              "repeat_factor": round(r_c[k], 3)} for k in range(nc)]
    Path(a.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(a.stats, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "class", "instances", "images", "repeat_factor"])
        w.writeheader()
        w.writerows(rows)
    print(f"train images {len(train_imgs)} -> balanced list {len(lines)}; repeat factors "
          + ", ".join(f"{n} {r:.2f}" for n, r in zip(NAMES, r_c)))
    print("wrote", root.parent / "balanced.yaml", "and", a.stats)


if __name__ == "__main__":
    main()

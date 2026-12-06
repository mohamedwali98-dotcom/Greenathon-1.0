"""Leakage check: 64-bit dHash distance from every test image to its nearest train / valid image.

    python data/leak_check.py --data D:/datasets/rayen5d.yaml --out results/p1_leak_check.csv
Near-duplicate = Hamming distance <= 5 (same frame or tile, re-encoded or slightly shifted).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dhash(p: Path) -> np.ndarray:
    g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).flatten())


def hashes(d: Path):
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
    return files, np.stack([dhash(p) for p in files])


def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.unpackbits(a[:, None, :] ^ b[None], axis=2).sum(2).min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/p1_leak_check.csv")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.data).read_text())
    root = Path(cfg["path"])
    test_files, test_h = hashes(root / cfg["test"])
    rows = {p.name: {"image": p.name} for p in test_files}
    for split in ("train", "val"):
        _, h = hashes(root / cfg[split])
        d = nearest(test_h, h)
        for p, v in zip(test_files, d):
            rows[p.name][f"min_dhash_to_{split}"] = int(v)
        print(f"test -> {split}: near-duplicates (<=5) {int((d <= 5).sum())}/{len(d)}, min {int(d.min())}, "
              f"median {float(np.median(d))}")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "min_dhash_to_train", "min_dhash_to_val"])
        w.writeheader()
        w.writerows(rows.values())


if __name__ == "__main__":
    main()

"""Figures for the SAM 2.1 copy-paste step (P3), from results/fm_sam_iou.csv and the synthetic images.

    python report/make_fm_figs.py [--synth D:/datasets/rayen5d_fmcp] [--n 6] [--seed 0]

Writes figures/p3_sam_audit.png (box-prompted SAM mask vs ground-truth polygon IoU, with the 0.7 gate)
and figures/p3_copypaste_examples.png (synthetic training images with their label polygons drawn).
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


def fig_audit(csv_path: Path, out: Path, gate: float = 0.7):
    ious = np.array([float(r["iou"]) for r in csv.DictReader(open(csv_path))])
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
    ax.hist(ious, bins=np.linspace(0, 1, 41), color=BLUE, edgecolor="white", linewidth=1)
    ax.axvline(gate, color=ORANGE, linewidth=2)
    kept = (ious >= gate).mean() * 100
    ax.text(gate - 0.01, ax.get_ylim()[1] * 0.9, f"gate {gate}: {kept:.1f} % kept", ha="right", fontsize=8.5, color=INK)
    ax.set_xlabel("IoU(SAM 2.1 mask, ground-truth polygon)", color=INK2, fontsize=9)
    ax.set_ylabel("instances", color=INK2, fontsize=9)
    ax.set_title(f"SAM 2.1 box-prompt audit: n = {len(ious)}, median IoU {np.median(ious):.3f}",
                 fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_examples(synth: Path, out: Path, n: int, seed: int):
    imgs = sorted((synth / "images" / "train").glob("*.jpg"))
    pick = random.Random(seed).sample(imgs, n)
    cols = 3
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(7.2, 2.5 * ((n + cols - 1) // cols)), dpi=200)
    for ax, p in zip(axes.flat, pick):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        ax.imshow(im)
        lab = synth / "labels" / "train" / (p.stem + ".txt")
        for line in lab.read_text().split("\n") if lab.exists() else []:
            v = line.split()
            if len(v) < 7:
                continue
            xy = np.array(v[1:], float).reshape(-1, 2) * [w, h]
            ax.fill(xy[:, 0], xy[:, 1], facecolor="none", edgecolor=ORANGE, linewidth=1)
            ax.text(xy[0, 0], xy[0, 1], NAMES[int(v[0])], fontsize=6, color="white",
                    bbox=dict(facecolor=INK, alpha=0.6, pad=1, linewidth=0))
        ax.axis("off")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="D:/datasets/rayen5d_fmcp")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    (REPO / "figures").mkdir(exist_ok=True)
    fig_audit(REPO / "results" / "fm_sam_iou.csv", REPO / "figures" / "p3_sam_audit.png")
    fig_examples(Path(a.synth), REPO / "figures" / "p3_copypaste_examples.png", a.n, a.seed)


if __name__ == "__main__":
    main()

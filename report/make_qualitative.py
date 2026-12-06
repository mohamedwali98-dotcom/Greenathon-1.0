"""Qualitative grid for the report: 3 best and 3 worst test images of the final model (success + failure cases).

    python report/make_qualitative.py      # -> figures/p4_qualitative.png

Per-image score = F1 of mask matches at IoU >= 0.5 (same class, greedy by score) between results/p4/gt_test.json
and results/p4/pred_test.json, predictions with score >= the val-picked mIoU threshold. Left: ground truth, right: prediction.
Only images with >= 2 GT instances are ranked, so the grid is not decided by single-object images.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pycocotools import mask as mu  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
IMG_DIR = Path("D:/datasets/rayen/the balanced dataset/dataset_yolo_seg_5D/images/test")
COLORS = {1: (230, 159, 0), 2: (86, 180, 233), 3: (0, 158, 115), 4: (240, 228, 66), 5: (0, 114, 178),
          6: (213, 94, 0), 7: (204, 121, 167)}  # Okabe-Ito, colour-blind safe


def rle_of(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        return mu.merge(mu.frPyObjects(seg, h, w))
    return seg if isinstance(seg["counts"], (bytes, str)) and "size" in seg else mu.frPyObjects(seg, h, w)


def f1(gts, preds, h, w):
    if not gts and not preds:
        return 1.0
    g = [rle_of(a, h, w) for a in gts]
    p = [rle_of(a, h, w) for a in preds]
    used, tp = set(), 0
    for j, pa in sorted(enumerate(preds), key=lambda t: -t[1]["score"]):
        if not g:
            break
        ious = mu.iou([p[j]], g, [0] * len(g))[0]
        for i in np.argsort(-ious):
            if ious[i] < 0.5:
                break
            if i not in used and gts[i]["category_id"] == pa["category_id"]:
                used.add(i)
                tp += 1
                break
    return 2 * tp / max(len(gts) + len(preds), 1)


def overlay(img, anns, h, w):
    out = img.copy()
    for a in anns:
        m = mu.decode(rle_of(a, h, w)).astype(bool)
        out[m] = (0.5 * out[m] + 0.5 * np.array(COLORS[a["category_id"]])).astype(np.uint8)
    return out


def main():
    gt = json.loads((REPO / "results/p4/gt_test.json").read_text())
    preds = json.loads((REPO / "results/p4/pred_test.json").read_text())
    thr = json.loads((REPO / "results/p4/metrics_test.json").read_text()).get("miou_threshold", 0.45)
    names = {c["id"]: c["name"] for c in gt["categories"]}
    by_g, by_p = {}, {}
    for a in gt["annotations"]:
        by_g.setdefault(a["image_id"], []).append(a)
    for a in preds:
        if a["score"] >= thr:
            by_p.setdefault(a["image_id"], []).append(a)
    scored = []
    for im in gt["images"]:
        gs = by_g.get(im["id"], [])
        if len(gs) >= 2:
            scored.append((f1(gs, by_p.get(im["id"], []), im["height"], im["width"]), im))
    scored.sort(key=lambda t: -t[0])
    pick = [("success", *s) for s in scored[:3]] + [("failure", *s) for s in scored[-3:]]
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.6))
    for k, (kind, score, im) in enumerate(pick):
        img = cv2.imread(str(IMG_DIR / im["file_name"]))[..., ::-1]
        h, w = im["height"], im["width"]
        r, c = k % 3, (k // 3) * 2
        axes[r, c].imshow(overlay(img, by_g.get(im["id"], []), h, w))
        axes[r, c].set_title(f"{kind}: ground truth", fontsize=8)
        axes[r, c + 1].imshow(overlay(img, by_p.get(im["id"], []), h, w))
        axes[r, c + 1].set_title(f"prediction, F1@0.5 = {score:.2f}", fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(COLORS[i]) / 255) for i in sorted(names)]
    fig.legend(handles, [names[i] for i in sorted(names)], loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = REPO / "figures" / "p4_qualitative.png"
    fig.savefig(out, dpi=200)
    print(out, [(k, round(s, 2), im["file_name"]) for k, s, im in pick])


if __name__ == "__main__":
    main()

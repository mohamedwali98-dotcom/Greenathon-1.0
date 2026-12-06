"""P4 evaluation: COCO ground truth from YOLO polygons, native-resolution mask predictions, pycocotools + mIoU.

    python eval/evaluate.py --weights best.pt --images D:/datasets/tunmed/base2/test/images --out results/p4
    python eval/evaluate.py --weights best.pt --images <jury test images> --gt-json <jury _annotations.coco.json> \
        --submission results/p4/Team_predictions.json        # official submission: ids remapped to the jury's GT

Protocol (same for every model): predictions at conf 0.001, max_det 100, imgsz 640; each mask is upsampled to the
original image size (letterbox removed) and RLE-encoded; COCOeval(iouType="segm") on native-resolution masks.
mIoU: semantic map per image (background + 7 classes; GT instances painted, predictions above a score threshold
painted in ascending score order so the most confident wins), TP / (TP + FP + FN) accumulated over the dataset,
mean over the 7 classes (background reported separately). The threshold is picked on valid, then applied to test.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65)


def list_images(img_dir) -> list[Path]:
    return sorted(p for p in Path(img_dir).iterdir() if p.suffix.lower() in IMG_EXT)


def label_path(img: Path) -> Path:
    """Ultralytics rule: the last /images/ in the path becomes /labels/, extension .txt."""
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def yolo_gt_to_coco(img_dir) -> dict:
    """COCO GT (ids: image = index + 1, category = class + 1) from <split>/labels/*.txt polygons, in pixels."""
    images, anns = [], []
    for i, p in enumerate(list_images(img_dir), 1):
        h, w = cv2.imread(str(p)).shape[:2]
        images.append({"id": i, "file_name": p.name, "width": w, "height": h})
        lbl = label_path(p)
        for line in (lbl.read_text().splitlines() if lbl.exists() else []):
            v = line.split()
            if len(v) < 7:
                continue
            xy = np.array(v[1:], dtype=float).reshape(-1, 2) * [w, h]
            poly = xy.flatten().tolist()
            rle = mask_utils.frPyObjects([poly], h, w)
            x0, y0 = xy.min(0)
            x1, y1 = xy.max(0)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": int(v[0]) + 1, "segmentation": [poly],
                         "area": float(mask_utils.area(mask_utils.merge(rle))),
                         "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "iscrowd": 0})
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)]
    return {"images": images, "annotations": anns, "categories": cats}


def name_to_cat(gt: dict) -> dict[int, int]:
    """Our class index -> GT category id, matched by name prefix (Roboflow exports spell 'Cardboar')."""
    out = {}
    for k, n in enumerate(NAMES):
        hits = [c["id"] for c in gt["categories"] if c["name"].lower()[:6] == n.lower()[:6]]
        if hits:
            out[k] = hits[-1]  # Roboflow id 0 is the super-category; real classes come after it
    missing = set(range(len(NAMES))) - set(out)
    if missing:
        raise ValueError(f"GT categories missing for {[NAMES[k] for k in missing]}: {gt['categories']}")
    return out


def gt_semantic(coco: COCO, img_id: int, h: int, w: int, cat_to_cls: dict[int, int]) -> np.ndarray:
    sem = np.zeros((h, w), np.uint8)
    for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, iscrowd=None)):
        sem[coco.annToMask(a).astype(bool)] = cat_to_cls[a["category_id"]] + 1
    return sem


def predict(weights, img_dir, gt: dict, conf=0.001, max_det=100, imgsz=640, device=None, batch=8):
    """Return (COCO detections list, confusion matrices per mIoU threshold)."""
    from ultralytics import YOLO
    from ultralytics.utils import ops

    model = YOLO(weights)
    cls_to_cat = name_to_cat(gt)
    cat_to_cls = {v: k for k, v in cls_to_cat.items()}
    by_name = {im["file_name"]: im for im in gt["images"]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
    nc = len(NAMES) + 1
    conf_mats = {t: np.zeros((nc, nc), np.int64) for t in THRESHOLDS}
    dets = []
    paths = [p for p in list_images(img_dir) if p.name in by_name]
    for s in range(0, len(paths), batch):
        chunk = paths[s:s + batch]
        for p, r in zip(chunk, model.predict([str(x) for x in chunk], conf=conf, max_det=max_det, imgsz=imgsz,
                                             device=device, verbose=False, retina_masks=False)):
            im = by_name[p.name]
            h, w = r.orig_shape
            sem_gt = gt_semantic(coco, im["id"], h, w, cat_to_cls)
            if r.masks is None:
                for t in THRESHOLDS:
                    conf_mats[t] += np.bincount(sem_gt.ravel() * nc, minlength=nc * nc).reshape(nc, nc)
                continue
            # (n, mh, mw) at the letterboxed inference size -> (n, h, w) at the original size, letterbox removed
            full = (ops.scale_masks(r.masks.data[None].float(), (h, w))[0] > 0.5).cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            boxes = r.boxes.xywh.cpu().numpy()
            for j in range(len(scores)):
                rle = mask_utils.encode(np.asfortranarray(full[j].astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                cx, cy, bw, bh = boxes[j]
                dets.append({"image_id": im["id"], "category_id": cls_to_cat[classes[j]], "segmentation": rle,
                             "bbox": [float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)],
                             "score": float(scores[j])})
            order = np.argsort(scores)  # ascending: most confident painted last
            for t in THRESHOLDS:
                sem = np.zeros((h, w), np.uint8)
                for j in order:
                    if scores[j] >= t:
                        sem[full[j]] = classes[j] + 1
                conf_mats[t] += np.bincount(sem_gt.ravel().astype(np.int64) * nc + sem.ravel(),
                                            minlength=nc * nc).reshape(nc, nc)
    return dets, conf_mats


def miou_from(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    return {"miou": float(iou[1:].mean()), "miou_with_bg": float(iou.mean()), "iou_bg": float(iou[0]),
            "per_class_iou": {n: float(v) for n, v in zip(NAMES, iou[1:])}}


def evaluate(gt_json, pred_json) -> dict:
    """pycocotools segm + bbox. Accepts paths or loaded objects. Keys: segm_mAP50_95, segm_mAP50, ..."""
    gt = json.loads(Path(gt_json).read_text()) if isinstance(gt_json, (str, Path)) else gt_json
    dets = json.loads(Path(pred_json).read_text()) if isinstance(pred_json, (str, Path)) else pred_json
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        for iou_type in ("segm", "bbox"):
            if not dets:
                out[f"{iou_type}_mAP50_95"] = out[f"{iou_type}_mAP50"] = 0.0
                continue
            E = COCOeval(coco, coco.loadRes(dets), iou_type)
            E.params.maxDets = [1, 10, 100]
            E.evaluate()
            E.accumulate()
            E.summarize()
            out[f"{iou_type}_mAP50_95"] = float(E.stats[0])
            out[f"{iou_type}_mAP50"] = float(E.stats[1])
            if iou_type == "segm":
                prec = E.eval["precision"]  # [T, R, K, A, M]
                per = {}
                for ki, cat in enumerate(E.params.catIds):
                    p = prec[:, :, ki, 0, -1]
                    name = next(c["name"] for c in gt["categories"] if c["id"] == cat)
                    per[name] = float(p[p > -1].mean()) if (p > -1).any() else None
                out["segm_per_class"] = per
    return out


def run(weights, images, out_dir, gt_json=None, miou_threshold=None, tag="test", device=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt = json.loads(Path(gt_json).read_text()) if gt_json else yolo_gt_to_coco(images)
    if not gt_json:
        (out_dir / f"gt_{tag}.json").write_text(json.dumps(gt))
    dets, cms = predict(weights, images, gt, device=device)
    (out_dir / f"pred_{tag}.json").write_text(json.dumps(dets))
    res = evaluate(gt, dets)
    mi = {t: miou_from(cm) for t, cm in cms.items()}
    thr = miou_threshold if miou_threshold is not None else max(mi, key=lambda t: mi[t]["miou"])
    res.update({"miou_threshold": thr, **mi[thr], "miou_by_threshold": {str(t): v["miou"] for t, v in mi.items()}})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--gt-json", help="official COCO GT; omit to build it from the YOLO labels next to --images")
    ap.add_argument("--val-images", help="pick the mIoU threshold on these images first")
    ap.add_argument("--out", default="results/p4")
    ap.add_argument("--submission", help="also copy the predictions here (e.g. TeamName_predictions.json)")
    a = ap.parse_args()
    thr = None
    if a.val_images:
        thr = run(a.weights, a.val_images, a.out, tag="val")["miou_threshold"]
    res = run(a.weights, a.images, a.out, a.gt_json, thr, tag="test")
    (Path(a.out) / "metrics_test.json").write_text(json.dumps(res, indent=2))
    if a.submission:
        Path(a.submission).write_text((Path(a.out) / "pred_test.json").read_text())
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=2))


if __name__ == "__main__":
    main()

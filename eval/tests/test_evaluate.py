import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.evaluate import evaluate, label_path, miou_from, name_to_cat  # noqa: E402


def _gt():
    h = w = 100
    anns, imgs = [], [{"id": 1, "file_name": "a.jpg", "width": w, "height": h}]
    for i, (cat, box) in enumerate([(1, (10, 10, 40, 40)), (7, (50, 50, 90, 80))], 1):
        x0, y0, x1, y1 = box
        poly = [x0, y0, x1, y0, x1, y1, x0, y1]
        anns.append({"id": i, "image_id": 1, "category_id": cat, "segmentation": [poly], "iscrowd": 0,
                     "area": float((x1 - x0) * (y1 - y0)), "bbox": [x0, y0, x1 - x0, y1 - y0]})
    cats = [{"id": k + 1, "name": n} for k, n in enumerate(
        ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"])]
    return {"images": imgs, "annotations": anns, "categories": cats}


def test_ground_truth_as_predictions_scores_100():
    gt = _gt()
    dets = []
    for a in gt["annotations"]:
        rle = mask_utils.merge(mask_utils.frPyObjects(a["segmentation"], 100, 100))
        rle["counts"] = rle["counts"].decode("ascii")
        dets.append({"image_id": 1, "category_id": a["category_id"], "segmentation": rle, "bbox": a["bbox"],
                     "score": 0.9})
    r = evaluate(gt, dets)
    assert abs(r["segm_mAP50_95"] - 1.0) < 1e-6
    assert abs(r["bbox_mAP50_95"] - 1.0) < 1e-6


def test_wrong_class_scores_zero():
    gt = _gt()
    dets = []
    for a in gt["annotations"]:
        rle = mask_utils.merge(mask_utils.frPyObjects(a["segmentation"], 100, 100))
        rle["counts"] = rle["counts"].decode("ascii")
        dets.append({"image_id": 1, "category_id": 3, "segmentation": rle, "bbox": a["bbox"], "score": 0.9})
    assert evaluate(gt, dets)["segm_mAP50_95"] == 0.0


def test_miou_from_confusion_matrix():
    cm = np.zeros((8, 8), np.int64)
    cm[0, 0] = 90          # background right
    cm[1, 1] = 6           # class 0: TP 6, FN 2 (predicted background), FP 2 (from background)
    cm[1, 0] = 2
    cm[0, 1] = 2
    r = miou_from(cm)
    assert abs(r["per_class_iou"]["Cardboard"] - 6 / 10) < 1e-9
    assert abs(r["iou_bg"] - 90 / 94) < 1e-9


def test_roboflow_category_names_map_by_prefix():
    gt = {"categories": [{"id": 0, "name": "litter"}] + [{"id": k + 1, "name": n} for k, n in enumerate(
        ["Cardboar", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"])]}
    m = name_to_cat(gt)
    assert m[0] == 1 and m[6] == 7


def test_label_path_follows_ultralytics_rule():
    assert label_path(Path("D:/d/images/test/x.jpg")) == Path("D:/d/labels/test/x.txt")
    assert label_path(Path("D:/d/test/images/x.png")) == Path("D:/d/test/labels/x.txt")

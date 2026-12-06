"""Second generalization row: re-score saved test predictions on the leak-free test subset (P3/P4).

    python eval/leak_free.py --run R0_baseline=results/p4_R0 --run R4_fmcp_long=results/p4 --max-dist 10 13

A test image is dropped when its dHash Hamming distance to the nearest train image (results/p1_leak_check.csv,
written by data/leak_check.py) is <= --max-dist. The saved gt_test.json / pred_test.json of each run are filtered
to the kept images and scored with the same pycocotools evaluator as P4 (eval/evaluate.py), no new inference.
mIoU is not re-computed (it needs the per-image semantic maps); the subset row reports mask/box mAP only.
-> results/p3_leak_free.csv (exp, max_dist, n_images, n_dropped, mask mAP50-95/50, box mAP50-95, full-test values)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.evaluate import evaluate  # noqa: E402


def leaky_images(rows, max_dist: int) -> set[str]:
    return {r["image"] for r in rows if int(r["min_dhash_to_train"]) <= max_dist}


def subset(gt: dict, dets: list, drop: set[str]):
    keep = {i["id"] for i in gt["images"] if i["file_name"] not in drop}
    g = {**gt, "images": [i for i in gt["images"] if i["id"] in keep],
         "annotations": [a for a in gt["annotations"] if a["image_id"] in keep]}
    return g, [d for d in dets if d["image_id"] in keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="EXP=DIR with gt_test.json + pred_test.json")
    ap.add_argument("--leak-csv", default=str(REPO / "results" / "p1_leak_check.csv"))
    ap.add_argument("--max-dist", type=int, nargs="+", default=[10])
    ap.add_argument("--out", default=str(REPO / "results" / "p3_leak_free.csv"))
    a = ap.parse_args()
    leak_rows = list(csv.DictReader(open(a.leak_csv)))
    out = []
    for spec in a.run:
        exp, d = spec.split("=", 1)
        gt = json.loads((Path(d) / "gt_test.json").read_text())
        dets = json.loads((Path(d) / "pred_test.json").read_text())
        full = evaluate(gt, dets)
        for md in a.max_dist:
            drop = leaky_images(leak_rows, md)
            g, dd = subset(gt, dets, drop)
            r = evaluate(g, dd)
            out.append({"exp": exp, "split": "test_leak_free", "max_dhash": md, "n_images": len(g["images"]),
                        "n_dropped": len(gt["images"]) - len(g["images"]),
                        "mask_map50_95": round(100 * r["segm_mAP50_95"], 2),
                        "mask_map50": round(100 * r["segm_mAP50"], 2),
                        "box_map50_95": round(100 * r["bbox_mAP50_95"], 2),
                        "full_test_mask_map50_95": round(100 * full["segm_mAP50_95"], 2)})
            print(out[-1])
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(a.out)


if __name__ == "__main__":
    main()

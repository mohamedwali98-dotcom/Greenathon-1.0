"""Paired bootstrap over test images for COCO mask mAP50-95: 95 % CI of each model and of their difference.

    python eval/bootstrap_ci.py --gt results/p4/gt_test.json \
        --a results/p4/pred_test.json --b results/p4_R0_long/pred_test.json \
        --labels R4_fmcp_long R0_long --out results/p3_bootstrap.json

pycocotools matches detections to ground truth once per image; each resample then re-runs only its accumulate step
(same sorting, 101-point interpolation, mean over IoU 0.50:0.95 and classes) on the drawn images, so the full-sample
value equals pycocotools' segm AP. Both models are scored on the same draws, which makes the difference paired.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REC = np.linspace(0.0, 1.0, 101)


def coco_eval_images(gt_path, pred_path) -> tuple[dict, int]:
    """Per category, one record per test image (None if the image has neither GT nor detections of it)."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
        ev = COCOeval(gt, gt.loadRes(str(pred_path)), "segm")
        ev.evaluate()
    p = ev.params
    n_img, n_area, md = len(p.imgIds), len(p.areaRng), p.maxDets[-1]
    per = {}
    for k, cat in enumerate(p.catIds):
        rows = []
        for i in range(n_img):
            e = ev.evalImgs[k * n_area * n_img + i]  # area index 0 = "all"
            if e is None:
                rows.append(None)
                continue
            rows.append({"scores": np.asarray(e["dtScores"][:md], float),
                         "tp": np.asarray(e["dtMatches"])[:, :md] > 0,
                         "ign": np.asarray(e["dtIgnore"])[:, :md].astype(bool),
                         "npig": int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0))})
        per[cat] = rows
    return per, n_img


def map_from(per: dict, idx) -> float:
    """COCO mAP50-95 over the images idx (repeats allowed), as pycocotools.accumulate + summarize."""
    out = []
    for rows in per.values():
        sel = [rows[i] for i in idx if rows[i] is not None]
        npig = sum(r["npig"] for r in sel)
        if npig == 0:
            continue  # pycocotools leaves this class at -1 and skips it
        n_t = sel[0]["tp"].shape[0]
        scores = np.concatenate([r["scores"] for r in sel])
        order = np.argsort(-scores, kind="mergesort")
        tp = np.concatenate([r["tp"] for r in sel], axis=1)[:, order]
        ign = np.concatenate([r["ign"] for r in sel], axis=1)[:, order]
        tps = np.cumsum(tp & ~ign, axis=1).astype(float)
        fps = np.cumsum(~tp & ~ign, axis=1).astype(float)
        for t in range(n_t):
            rc = tps[t] / npig
            pr = tps[t] / (fps[t] + tps[t] + np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
            inds = np.searchsorted(rc, REC, side="left")
            q = np.zeros(len(REC))
            ok = inds < len(pr)
            q[ok] = pr[inds[ok]]
            out.append(q.mean())
    return float(np.mean(out)) if out else float("nan")


def paired_bootstrap(per_a: dict, per_b: dict, n: int, b: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    full = np.arange(n)
    ma, mb = map_from(per_a, full), map_from(per_b, full)
    sa, sb = np.empty(b), np.empty(b)
    for j in range(b):
        idx = rng.integers(0, n, n)
        sa[j], sb[j] = map_from(per_a, idx), map_from(per_b, idx)
    d = sa - sb
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    p = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
    return {"n_images": n, "n_boot": b, "seed": seed,
            "a": {"map": ma, "ci": ci(sa)}, "b": {"map": mb, "ci": ci(sb)},
            "diff": {"mean": ma - mb, "ci": ci(d), "p": p}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--a", required=True, help="predictions of the model of interest (COCO results JSON)")
    ap.add_argument("--b", required=True, help="predictions of the comparison model")
    ap.add_argument("--labels", nargs=2, default=["a", "b"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    per_a, n = coco_eval_images(a.gt, a.a)
    per_b, n_b = coco_eval_images(a.gt, a.b)
    assert n == n_b
    res = paired_bootstrap(per_a, per_b, n, a.n_boot, a.seed)
    res["labels"] = {"a": a.labels[0], "b": a.labels[1]}
    for k in ("a", "b"):  # percent, like every other table
        res[k] = {"map": 100 * res[k]["map"], "ci": [100 * v for v in res[k]["ci"]]}
    res["diff"] = {"mean": 100 * res["diff"]["mean"], "ci": [100 * v for v in res["diff"]["ci"]], "p": res["diff"]["p"]}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

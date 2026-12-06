"""P3/P4 tables and figures from every results/<exp>_s<seed>.json (written by train/run_exp.py).

    python report/make_p3p4.py --baseline R0_baseline --final R4_fmcp_long --class-baseline R0_long

Writes tables/p3_ablation_full.csv (every metric: mean, std, n, delta vs baseline, Welch p),
tables/p3_per_class.csv, figures/p3_ablation.png, figures/p3_per_class.png.
All metrics in percent, test split unless the column says val. The figures and the per-class table use the
COCO (pycocotools) evaluation, the same numbers as the report tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ORDER = ["R0_baseline", "R1_hires", "R2_fmcp", "R3_full", "R3_dinov2_fmcp", "R0_long", "R4_fmcp_long"]
LABELS = {"R0_baseline": "R0 baseline\n25 ep", "R1_hires": "R1 + hi-res\nmasks", "R2_fmcp": "R2 + SAM 2.1\ncopy-paste",
          "R3_full": "R3 full\n(R1 + R2)", "R3_dinov2_fmcp": "R2 + DINOv2\nfeat. distill.", "R0_long": "R0 baseline\n50 ep", "R4_fmcp_long": "R4 = R2\n50 ep"}
METRICS = [("mask_map50_95", "mask mAP50-95"), ("mask_map50", "mask mAP50"),
           ("coco_mask_map50_95", "COCO mask mAP50-95"), ("miou", "mIoU"),
           ("box_map50_95", "box mAP50-95"), ("val_mask_map50_95", "val mask mAP50-95")]
NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


def load(results: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for p in sorted(results.glob("*_s*.json")):
        m = re.match(r"^(?P<exp>.+)_s(?P<seed>\d+)\.json$", p.name)
        if not m or m["exp"] not in ORDER:
            continue
        runs.setdefault(m["exp"], []).append(json.loads(p.read_text()))
    return runs


def summary(vals: list[float]) -> tuple[float, float | None]:
    v = np.asarray(vals, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else None)


def welch(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def ablation_rows(runs, baseline):
    rows = []
    for exp in [e for e in ORDER if e in runs]:
        row = {"exp": exp, "n": len(runs[exp]), "seeds": " ".join(str(r["seed"]) for r in runs[exp])}
        for key, _ in METRICS:
            vals = [r["metrics"][key] for r in runs[exp] if key in r["metrics"]]
            base = [r["metrics"][key] for r in runs.get(baseline, []) if key in r["metrics"]]
            if not vals:
                continue
            mean, std = summary(vals)
            row[f"{key}_mean"] = round(mean, 2)
            row[f"{key}_std"] = None if std is None else round(std, 2)
            if base and exp != baseline:
                row[f"{key}_delta"] = round(mean - float(np.mean(base)), 2)
                p = welch(vals, base)
                row[f"{key}_p"] = None if p is None else round(p, 4)
        rows.append(row)
    return rows


def per_class(runs, exp):
    out = {}
    for n in NAMES:
        vals = [100 * r["metrics"]["coco_mask_per_class"][n] for r in runs.get(exp, []) if "coco_mask_per_class" in r["metrics"]]
        out[n] = float(np.mean(vals)) if vals else None
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_ablation(rows, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    xs = np.arange(len(rows))
    k = "coco_mask_map50_95"
    means = [r[f"{k}_mean"] for r in rows]
    errs = [r[f"{k}_std"] or 0 for r in rows]
    ax.bar(xs, means, width=0.55, color=BLUE, edgecolor="white", linewidth=2)
    ax.errorbar(xs, means, yerr=errs, fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    for x, r in zip(xs, rows):
        txt = f"{r[f'{k}_mean']:.2f}" + (f" ± {r[f'{k}_std']:.2f}" if r[f"{k}_std"] else "")
        txt += f"\n(n={r['n']})"
        ax.text(x, r[f"{k}_mean"] + (r[f"{k}_std"] or 0) + 0.4, txt, ha="center", va="bottom",
                fontsize=8.5, color=INK)
    ax.set_xticks(xs, [LABELS[r["exp"]] for r in rows], fontsize=8.5)
    lo = min(means) - 6
    ax.set_ylim(max(0, lo), max(m + e for m, e in zip(means, errs)) + 4)
    ax.set_ylabel("test mask mAP50-95 (%)", color=INK2, fontsize=9)
    one = all(r["n"] == 1 for r in rows)
    ax.set_title("Ablation, test split, COCO mask mAP50-95" + (" (one seed per row)" if one else " (mean ± std over seeds)"),
                 fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_per_class(base, final, base_name, final_name, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    xs = np.arange(len(NAMES))
    w = 0.38
    b = [base[n] or 0 for n in NAMES]
    f = [final[n] or 0 for n in NAMES]
    ax.bar(xs - w / 2 - 0.01, b, w, color=BLUE, label=base_name, edgecolor="white", linewidth=2)
    ax.bar(xs + w / 2 + 0.01, f, w, color=ORANGE, label=final_name, edgecolor="white", linewidth=2)
    for x, bv, fv in zip(xs, b, f):
        d = fv - bv
        ax.text(x, max(bv, fv) + 1, f"{d:+.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(xs, NAMES, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("test mask mAP50-95 (%)", color=INK2, fontsize=9)
    ax.set_title("Per-class test mask AP50-95, COCO evaluation (labels: final minus baseline)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncols=2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--baseline", default="R0_baseline")
    ap.add_argument("--final", default="R3_full")
    ap.add_argument("--class-baseline", help="baseline of the per-class comparison (default: --baseline)")
    a = ap.parse_args()
    runs = load(Path(a.results))
    rows = ablation_rows(runs, a.baseline)
    (REPO / "tables").mkdir(exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(REPO / "tables" / "p3_ablation_full.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cb = a.class_baseline or a.baseline
    base, final = per_class(runs, cb), per_class(runs, a.final)
    with open(REPO / "tables" / "p3_per_class.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", cb, a.final, "delta"])
        for n in NAMES:
            d = None if base[n] is None or final[n] is None else round(final[n] - base[n], 2)
            w.writerow([n, base[n] and round(base[n], 2), final[n] and round(final[n], 2), d])
    (REPO / "figures").mkdir(exist_ok=True)
    fig_ablation(rows, REPO / "figures" / "p3_ablation.png")
    if a.final in runs:
        fig_per_class(base, final, LABELS[cb], LABELS[a.final], REPO / "figures" / "p3_per_class.png")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

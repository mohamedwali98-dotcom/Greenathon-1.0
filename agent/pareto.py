"""Accuracy–latency–energy Pareto front from run JSONs + phone benchmark CSVs.

Accuracy = mean over seeds of the run metric (default metrics.mask_map50_95).
Latency/energy come from results/bench_phone.csv (p50_ms, p95_ms, fps) and
results/energy_phone.csv (J_per_img, fps_per_W), joined on `exp` (and `variant`
when both CSVs have it).

    python agent/pareto.py --results results --out-csv results/pareto.csv --out-png figures/pareto.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from make_ablation import get_metric, load_runs

COLUMNS = ["exp", "variant", "acc", "p50_ms", "p95_ms", "fps", "J_per_img", "fps_per_W", "pareto"]


def pareto_mask(acc, lat, en):
    """Appendix A (tested): maximise acc, minimise latency and energy."""
    pts = np.stack([-np.asarray(acc), np.asarray(lat), np.asarray(en)], 1)  # all to minimise
    keep = np.ones(len(pts), bool)
    for i in range(len(pts)):
        dominated = np.all(pts <= pts[i], 1) & np.any(pts < pts[i], 1)
        keep[i] = not dominated.any()
    return keep


def _num(row, key):
    value = (row or {}).get(key, "")
    return float(value) if value not in ("", None) else None


def mean_accuracy(runs, metric):
    by_exp = {}
    for run in runs:
        value = get_metric(run, metric)
        if value is not None:
            by_exp.setdefault(run["exp"], []).append(value)
    return {exp: float(np.mean(v)) for exp, v in by_exp.items()}


def join(acc_by_exp, bench_rows, energy_rows):
    """One point per bench row that has accuracy, p50_ms and J_per_img."""
    use_variant = (bool(bench_rows) and bool(energy_rows)
                   and "variant" in bench_rows[0] and "variant" in energy_rows[0])

    def key(row):
        return (row["exp"], row.get("variant", "") if use_variant else "")

    energy = {key(r): r for r in energy_rows}
    points = []
    for b in bench_rows:
        e = energy.get(key(b))
        point = {"exp": b["exp"], "variant": b.get("variant", ""), "acc": acc_by_exp.get(b["exp"]),
                 "p50_ms": _num(b, "p50_ms"), "p95_ms": _num(b, "p95_ms"), "fps": _num(b, "fps"),
                 "J_per_img": _num(e, "J_per_img"), "fps_per_W": _num(e, "fps_per_W")}
        if None not in (point["acc"], point["p50_ms"], point["J_per_img"]):
            points.append(point)
    return points


def read_board_csv(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"missing {path}: run the phone benchmark (deploy/) first")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and "exp" not in rows[0]:
        raise SystemExit(f"{path} needs an 'exp' column naming the run row (e.g. R3_distill)")
    return rows


def plot(points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    lat = [p["p50_ms"] for p in points]
    acc = [p["acc"] for p in points]
    en = [p["J_per_img"] for p in points]
    sc = ax.scatter(lat, acc, c=en, cmap="viridis", s=60, edgecolors="none")
    front = sorted((p for p in points if p["pareto"]), key=lambda p: p["p50_ms"])
    ax.scatter([p["p50_ms"] for p in front], [p["acc"] for p in front], s=180,
               facecolors="none", edgecolors="crimson", linewidths=1.5, label="Pareto (non-dominated)")
    ax.plot([p["p50_ms"] for p in front], [p["acc"] for p in front], color="crimson", lw=1, ls="--")
    for p in points:
        label = p["exp"] + (f" ({p['variant']})" if p["variant"] else "")
        ax.annotate(label, (p["p50_ms"], p["acc"]), textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.margins(x=0.2, y=0.1)  # room for the point labels
    fig.colorbar(sc, ax=ax, label="Energy (J / image)")
    ax.set_xlabel("Phone latency p50 (ms)")
    ax.set_ylabel("Mask mAP50-95")
    ax.set_title("Accuracy–latency–energy trade-off")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--bench", default=None, help="default: <results>/bench_phone.csv")
    ap.add_argument("--energy", default=None, help="default: <results>/energy_phone.csv")
    ap.add_argument("--metric", default="metrics.mask_map50_95")
    ap.add_argument("--out-csv", default="results/pareto.csv")
    ap.add_argument("--out-png", default="figures/pareto.png")
    a = ap.parse_args(argv)
    res = Path(a.results)
    bench = read_board_csv(a.bench or res / "bench_phone.csv")
    energy = read_board_csv(a.energy or res / "energy_phone.csv")
    points = join(mean_accuracy(load_runs(res), a.metric), bench, energy)
    if not points:
        raise SystemExit("no run has both accuracy and phone latency/energy numbers")
    mask = pareto_mask([p["acc"] for p in points], [p["p50_ms"] for p in points],
                       [p["J_per_img"] for p in points])
    for p, keep in zip(points, mask):
        p["pareto"] = bool(keep)

    out_csv = Path(a.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for p in points:
            w.writerow({k: "" if p[k] is None else p[k] for k in COLUMNS})
    plot(points, a.out_png)
    print(f"wrote {out_csv} and {a.out_png} ({int(mask.sum())}/{len(points)} on the front)")
    return points


if __name__ == "__main__":
    main()

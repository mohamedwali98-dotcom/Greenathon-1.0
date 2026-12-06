"""Rebuild the P3 ablation table from every results/<exp>_s<seed>.json.

Per experiment row: mean, sample std (ddof=1), 95 % CI (mean ± t(0.975, n-1)·std/√n),
Δ vs previous row, Δ vs baseline, Welch t-test p-value vs baseline.

    python agent/make_ablation.py --results results --out tables/p3_ablation.csv
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

COLUMNS = ["exp", "n", "seeds", "mean", "std", "ci95_low", "ci95_high",
           "delta_vs_prev", "delta_vs_baseline", "p_welch_vs_baseline"]
RUN_FILE = re.compile(r"^(?P<exp>.+)_s(?P<seed>\d+)\.json$")


def load_runs(results_dir):
    """Read every <exp>_s<seed>.json; exp/seed fall back to the file name."""
    runs = []
    for path in sorted(Path(results_dir).glob("*_s*.json")):
        m = RUN_FILE.match(path.name)
        if not m:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"warning: skipping unreadable {path.name}: {e}", file=sys.stderr)
            continue
        data.setdefault("exp", m["exp"])
        data.setdefault("seed", int(m["seed"]))
        runs.append(data)
    return runs


def get_metric(run, metric):
    """Dotted path lookup, e.g. 'metrics.mask_map50_95'. None if absent."""
    value = run
    for key in metric.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return float(value) if isinstance(value, (int, float)) else None


def ci95(values):
    """(mean, sample std, CI half-width); std and half-width are None when n < 2."""
    v = np.asarray(values, dtype=float)
    mean = float(v.mean())
    if len(v) < 2:
        return mean, None, None
    std = float(v.std(ddof=1))
    t = stats.t.ppf(0.975, len(v) - 1)
    return mean, std, float(t * std / np.sqrt(len(v)))


def build_ablation(runs, metric="metrics.mask_map50_95", baseline=None, order=None):
    groups = {}
    for run in runs:
        value = get_metric(run, metric)
        if value is None:
            print(f"warning: {run['exp']} seed {run['seed']} has no {metric}; skipped",
                  file=sys.stderr)
            continue
        groups.setdefault(run["exp"], []).append((int(run["seed"]), value))

    order = list(order or [])
    exps = [e for e in order if e in groups] + sorted(e for e in groups if e not in order)
    if not exps:
        return []
    baseline = baseline if baseline in groups else exps[0]
    base_vals = [v for _, v in groups[baseline]]
    base_mean = float(np.mean(base_vals))

    rows, prev_mean = [], None
    for exp in exps:
        pairs = sorted(groups[exp])
        vals = [v for _, v in pairs]
        mean, std, half = ci95(vals)
        p = None
        if exp != baseline and len(vals) >= 2 and len(base_vals) >= 2:
            p = float(stats.ttest_ind(vals, base_vals, equal_var=False).pvalue)
        rows.append({
            "exp": exp,
            "n": len(vals),
            "seeds": ";".join(str(s) for s, _ in pairs),
            "mean": mean,
            "std": std,
            "ci95_low": None if half is None else mean - half,
            "ci95_high": None if half is None else mean + half,
            "delta_vs_prev": None if prev_mean is None else mean - prev_mean,
            "delta_vs_baseline": mean - base_mean,
            "p_welch_vs_baseline": p,
        })
        prev_mean = mean
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({k: "" if row[k] is None else row[k] for k in COLUMNS})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="tables/p3_ablation.csv")
    ap.add_argument("--metric", default="metrics.mask_map50_95",
                    help="dotted path inside each run JSON")
    ap.add_argument("--baseline", default=None, help="default: first row")
    ap.add_argument("--order", default="", help="comma-separated row order")
    a = ap.parse_args(argv)
    order = [e for e in a.order.split(",") if e]
    rows = build_ablation(load_runs(a.results), a.metric, a.baseline, order)
    write_csv(rows, a.out)
    print(f"wrote {a.out} ({len(rows)} rows)")
    return rows


if __name__ == "__main__":
    main()

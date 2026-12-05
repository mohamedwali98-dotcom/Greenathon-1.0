"""Report figures for M3.12 -> figures/llm_*.png (+ figures/llm_CAPTIONS.md).

    python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md

Statistics are recomputed from the detections with llm/priority.py; the report page and the guard example
read the real results/llm_report.md written by `python -m llm.report`. No LLM call is made here.
"""
from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from llm.guard import _NUM, _matches, check  # noqa: E402
from llm.ingest import CLASSES, load_detections  # noqa: E402
from llm.priority import compute, load_config, stats_numbers  # noqa: E402

HERE = Path(__file__).parent
# Reference categorical palette, fixed order by class (dataviz skill, light mode).
CLASS_COLORS = dict(zip(CLASSES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
GOOD, CRITICAL = "#006c10", "#dc3c3d"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pipeline(path):
    fig, ax = plt.subplots(figsize=(14.5, 4.6))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    boxes = [
        (0.1, "Drone detections", "CSV / JSON /\nCOCO + GPS"),
        (2.05, "ingest.py", "validate, one\nrecord per object"),
        (4.1, "priority.py", "stats per zone,\nchange, score"),
        (6.15, "vdb.py (Chroma)", "nomic-embed-text\nKB + zone docs"),
        (8.2, "qwen3:4b (Ollama)", "prose only,\nper zone + summary"),
        (10.25, "guard.py", "every number must\nbe a computed stat"),
        (12.3, "llm_report.md", "tables by Python,\nprose by LLM"),
    ]
    w, h, y = 1.85, 1.4, 2.2
    for x, title, sub in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#f4f8fe", ec=BLUE, lw=1.2))
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="center", weight="bold", color=INK, fontsize=9.5)
        ax.text(x + w / 2, y + 0.45, sub, ha="center", va="center", color=INK2, fontsize=8.5)
    for (x, *_), (nx, *_) in zip(boxes, boxes[1:]):
        ax.annotate("", (nx, y + h / 2), (x + w, y + h / 2), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    # knowledge base feeding the vector DB
    ax.add_patch(FancyBboxPatch((6.0, 0.35), w + 0.3, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=INK2, lw=1, ls="--"))
    ax.text(6.15 + w / 2, 0.8, "llm/kb/  hazard notes,\ncleanup guide, SDG 14/15", ha="center", va="center",
            color=INK2, fontsize=8.5)
    ax.annotate("", (6.15 + w / 2, y), (6.15 + w / 2, 1.25), arrowprops=dict(arrowstyle="-|>", color=INK2))
    # stats go straight into the prompt and the tables
    ax.annotate("", (8.2 + w / 2, y + h), (4.1 + w / 2, y + h), arrowprops=dict(
        arrowstyle="-|>", color=BLUE, connectionstyle="arc3,rad=-0.25", lw=1))
    ax.text(6.15 + w / 2, 4.45, "computed numbers go into the prompt (FACTS) and the tables", ha="center",
            color=BLUE, fontsize=8.5)
    # guard failure path
    ax.add_patch(FancyBboxPatch((12.3, 0.35), w, 0.9, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=CRITICAL, lw=1))
    ax.text(12.3 + w / 2, 0.8, "stats-only report\n(exit code 2)", ha="center", va="center", color=INK, fontsize=8.5)
    ax.annotate("", (12.3, 0.8), (10.25 + w / 2, y), arrowprops=dict(arrowstyle="-|>", color=CRITICAL,
                                                                    connectionstyle="angle,angleA=-90,angleB=180"))
    ax.text(10.25 + w / 2 + 0.08, 1.55, "rejected twice /\nOllama down", color=CRITICAL, fontsize=8, va="center")
    _save(fig, path)


def priority_bars(stats, path):
    zones = stats.zones
    fig, ax = plt.subplots(figsize=(7.5, 0.6 + 0.65 * len(zones)))
    labels = [f"#{z.rank}  {z.zone}" for z in zones][::-1]
    vals = [z.score for z in zones][::-1]
    ax.barh(labels, vals, color=BLUE, height=0.55)
    top = max(vals) or 1
    for i, z in enumerate(zones[::-1]):
        d = "?" if z.dist_to_water_m is None else f"{z.dist_to_water_m:g} m"
        ax.text(z.score + top * 0.015, i, f"{z.score:.3f}  ({z.count} items, {d} from water)",
                va="center", color=INK, fontsize=9)
    ax.set_xlim(0, top * 1.6)
    ax.set_xlabel("Cleaning-priority score (proximity × Σ hazard × density × area)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title(f"Cleaning priority per zone, flight {stats.current_flight}", loc="left", color=INK)
    _save(fig, path)


def class_charts(stats, path):
    zones = sorted(stats.zones, key=lambda z: z.zone)
    present = [c for c in CLASSES if any(c in z.by_class for z in zones)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    n = len(present)
    bw = 0.8 / max(n, 1)
    for ax, key, label in ((axes[0], "count", "Items"), (axes[1], "density", "Items per 100 m²")):
        for j, c in enumerate(present):
            xs = [i - 0.4 + bw * (j + 0.5) for i in range(len(zones))]
            vals = [getattr(z.by_class[c], key) if c in z.by_class else 0 for z in zones]
            ax.bar(xs, vals, width=bw * 0.9, color=CLASS_COLORS[c], label=c)
        ax.set_xticks(range(len(zones)), [z.zone for z in zones])
        ax.set_ylabel(label)
        if key == "count":
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_title("Detections per class and zone", loc="left", color=INK)
    axes[1].set_title("Density per class and zone", loc="left", color=INK)
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Flight {stats.current_flight} (confidence ≥ threshold)", x=0.01, ha="left", color=INK2, fontsize=9)
    _save(fig, path)


def report_page(report: Path, path, max_lines: int = 70):
    lines, table = [], []

    def flush():
        if table:
            rows = [[c.strip() for c in r.strip("|").split("|")] for r in table if not set(r) <= set("|-")]
            widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
            for k, r in enumerate(rows):
                lines.append("  ".join(c.ljust(wd) for c, wd in zip(r, widths)))
                if k == 0:
                    lines.append("  ".join("-" * wd for wd in widths))
            table.clear()

    for raw in report.read_text(encoding="utf-8").splitlines():
        if raw.startswith("|"):
            table.append(raw)
            continue
        flush()
        lines += textwrap.wrap(raw, 110) or [""]
    flush()
    lines = lines[:max_lines]
    fig = plt.figure(figsize=(8.27, 11.69))  # A4
    fig.text(0.04, 0.985, f"{report.as_posix()} (first {len(lines)} lines)", color=INK2, fontsize=7, va="top")
    for i, ln in enumerate(lines):
        style = dict(family="monospace", fontsize=6.4, color=INK, va="top")
        if ln.startswith("#"):
            style.update(weight="bold", color=BLUE if ln.startswith("# ") else INK)
        fig.text(0.04, 0.965 - i * 0.0135, ln, **style)
    _save(fig, path)


def guard_example(stats, report: Path, path):
    md = report.read_text(encoding="utf-8")
    m = re.search(r"### 1\. Zone \S+\n\n(.+?)\n", md)
    real = m.group(1) if m else "Zone prose not found."
    first = real.split(". ")[0] + "."
    invented = first + " About 37 bottles and 2.5 m2 of foam were also seen."
    allowed = stats_numbers(stats)
    tokens = [t.group() for t in _NUM.finditer(invented)]
    bad = check(invented, allowed)
    fig = plt.figure(figsize=(10, 2.2 + 0.32 * len(tokens)))
    fig.text(0.02, 0.97, "Number guard on LLM text: first sentence from the real qwen3:4b report, "
             "plus one sentence with invented numbers", color=INK, weight="bold", va="top", fontsize=10)
    y = 0.86
    for ln in textwrap.wrap(invented, 120):
        fig.text(0.02, y, ln, family="monospace", fontsize=8.5, color=INK, va="top")
        y -= 0.07
    y -= 0.03
    fig.text(0.02, y, "token", weight="bold", fontsize=9, va="top")
    fig.text(0.16, y, "guard verdict", weight="bold", fontsize=9, va="top")
    for t in tokens:
        y -= 0.065
        ok = _matches(t, allowed)
        fig.text(0.02, y, t, family="monospace", fontsize=9, va="top", color=INK)
        fig.text(0.16, y, "✓ accepted: equals a computed statistic" if ok else "✗ rejected: not in the statistics",
                 fontsize=9, va="top", color=GOOD if ok else CRITICAL)
    y -= 0.09
    fig.text(0.02, y, f"check() returned {bad}  ->  text is re-asked once, then the report falls back to tables only.",
             family="monospace", fontsize=8.5, va="top", color=INK2)
    _save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--detections", default=str(HERE / "tests" / "data" / "detections.csv"))
    ap.add_argument("--report", default="results/llm_report.md")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--out-dir", default="figures")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = compute(load_detections(a.detections).detections, load_config(a.config))
    report = Path(a.report)
    pipeline(out / "llm_pipeline.png")
    priority_bars(stats, out / "llm_priority_by_zone.png")
    class_charts(stats, out / "llm_class_counts_density.png")
    report_page(report, out / "llm_report_page.png")
    guard_example(stats, report, out / "llm_guard_rejection.png")
    src = Path(a.detections).name
    cmd = f"llm/.venv/Scripts/python -m llm.make_figures --detections {Path(a.detections).as_posix()} --report {report.as_posix()}"
    fixture = " Uses the test-fixture detections, not a real flight." if "tests" in Path(a.detections).parts else ""
    caps = {
        "llm_pipeline.png": "M3.12 pipeline: drone detections -> stats/priority -> Chroma RAG -> qwen3:4b -> number guard -> report (diagram drawn by the script, not data).",
        "llm_priority_by_zone.png": f"Cleaning-priority score per zone for flight {stats.current_flight}, ranked, from `{src}`.{fixture}",
        "llm_class_counts_density.png": f"Detections and density (items per 100 m²) per class and zone, flight {stats.current_flight}, from `{src}`.{fixture}",
        "llm_report_page.png": f"First page of `{report.as_posix()}` as written by `python -m llm.report` (real qwen3:4b run via Ollama).{fixture}",
        "llm_guard_rejection.png": "Number guard example: a real qwen3:4b sentence from the report is accepted; an appended sentence with invented numbers (37, 2.5) is rejected. The appended sentence is written by hand to show the check; the guard verdicts come from `llm/guard.py`.",
    }
    lines = ["# llm figures (M3.12)", "",
             "Report command (run first): `llm/.venv/Scripts/python -m llm.report --detections "
             f"{Path(a.detections).as_posix()} --out {report.as_posix()}`", ""]
    lines += [f"- `{k}`: {v} Command: `{cmd}`" for k, v in caps.items()]
    (out / "llm_CAPTIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", ", ".join(caps))


if __name__ == "__main__":
    main()

"""RAG cleanup report: stats + retrieved context -> qwen3:4b prose -> number guard -> markdown.

    python -m llm.report --detections <path> --out results/llm_report.md
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import requests

from llm import ollama
from llm.guard import check
from llm.ingest import load_detections
from llm.priority import compute, load_config, stats_numbers
from llm.vdb import build, zone_doc

HERE = Path(__file__).parent
SYSTEM = (
    "You write short sections of a beach litter cleanup report for a municipal cleanup crew. "
    "Use only the FACTS and CONTEXT you are given. Every number you write must be copied exactly "
    "from FACTS; never invent or compute numbers, dates, years or percentages. "
    "Plain prose, no headings, no lists, no tables."
)


def strip_thinking(text: str) -> str:
    """Backstop in case reasoning reaches the content: drop <think> blocks and anything before a stray </think>."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.rsplit("</think>", 1)[-1].strip()


def _fmt_dist(d):
    return "unknown" if d is None else f"{d:g}"


def _fmt_change(c):
    return "n/a" if c is None else f"{c:+d}"


def _stats_table(stats) -> str:
    prev = stats.previous_flight or "previous"
    rows = ["| Zone | Items | By class | Density (items/100 m²) | Covered area (m²) | Distance to water (m) | Change vs " + prev + " |",
            "|---|---|---|---|---|---|---|"]
    for z in sorted(stats.zones, key=lambda z: z.zone):
        by = ", ".join(f"{c} {s.count}" for c, s in z.by_class.items()) or "none"
        dens = sum(s.density for s in z.by_class.values())
        rows.append(f"| {z.zone} | {z.count} | {by} | {dens:.2f} | {z.area_m2:.3f} | "
                    f"{_fmt_dist(z.dist_to_water_m)} | {_fmt_change(z.change)} |")
    return "\n".join(rows)


def _priority_table(stats) -> str:
    rows = ["| Rank | Zone | Score | Score (% of top) | Water proximity factor | Main class (by density × area) |",
            "|---|---|---|---|---|---|"]
    for z in stats.zones:
        rows.append(f"| {z.rank} | {z.zone} | {z.score:.3f} | {z.score_norm:.1f} | {z.proximity:.2f} | {_main_class(z)} |")
    return "\n".join(rows)


def _main_class(z) -> str:
    if not z.by_class:
        return "none"
    return max(z.by_class.items(), key=lambda kv: (kv[1].density * kv[1].area_m2, kv[0]))[0]


def _header(stats) -> str:
    prev = f", compared with flight {stats.previous_flight}" if stats.previous_flight else ""
    return (f"# Beach litter cleanup report: flight {stats.current_flight}\n\n"
            f"Generated locally. All figures are computed by `llm/priority.py`{prev}; "
            "the language model only writes the prose and is checked by a number guard.\n")


def _method(notes) -> str:
    out = ["## Method and sources", "",
           "Priority score per zone = water proximity factor × Σ over classes (hazard weight × items per 100 m² × covered area m²); "
           "proximity factor = 1 + exp(−distance to water / scale). Weights and zone sizes: `llm/config.yaml`. "
           "Context retrieved from `llm/kb/` (UNEP, GESAMP, OSPAR, JRC MSFD guidance, NOAA, UN SDG 14/15, Boudouresque et al.)."]
    if notes:
        out += ["", "Input notes:"] + [f"- {n}" for n in notes]
    return "\n".join(out) + "\n"


def render_stats_only(stats, notes=(), reason: str = "") -> str:
    parts = [_header(stats)]
    if reason:
        parts.append(f"> **Statistics-only report.** {reason}\n")
    parts += ["## Per-zone statistics\n", _stats_table(stats) + "\n",
              "## Cleaning priorities\n", _priority_table(stats) + "\n", _method(notes)]
    return "\n".join(parts)


def _facts(z, stats) -> str:
    lines = [zone_doc(z, stats),
             f"Priority score {z.score:.3f} ({z.score_norm:.1f} % of the top zone); water proximity factor {z.proximity:.2f}; "
             f"zone area {z.zone_area_m2:g} m2; covered area {z.area_m2:.3f} m2."]
    for c, s in z.by_class.items():
        lines.append(f"{c}: {s.count} items, density {s.density:.2f} per 100 m2, area {s.area_m2:.3f} m2.")
    return "\n".join(lines)


def _ask(chat, model, user: str, allowed: set[float]) -> str | None:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = strip_thinking(chat(messages, model=model))
    bad = check(text, allowed)
    if not bad:
        return text
    messages += [{"role": "assistant", "content": text},
                 {"role": "user", "content": f"These numbers are not in FACTS: {', '.join(bad)}. "
                                             "Rewrite the same text using only numbers from FACTS, or no numbers."}]
    text = strip_thinking(chat(messages, model=model))
    return None if check(text, allowed) else text


def build_report(stats, store, chat=ollama.chat, model: str = "qwen3:4b", notes=()) -> tuple[str, bool]:
    """Return (markdown, ok). ok=False means the guard rejected the LLM text and the stats-only report is returned."""
    allowed = stats_numbers(stats)
    sections = []
    for z in stats.zones:
        if z.count == 0:
            sections.append((z, f"No litter detected in this flight ({_fmt_change(z.change)} items vs flight "
                                f"{stats.previous_flight}). Keep in the routine survey; no cleanup needed."))
            continue
        context = "\n\n".join(store.query(_facts(z, stats), k=4))
        user = (f"CONTEXT:\n{context}\n\nFACTS:\n{_facts(z, stats)}\n\n"
                f"In 2 to 4 sentences, explain why zone {z.zone} has priority rank {z.rank} (hazard of its classes, "
                "density, covered area, closeness to water, change since the previous flight), then write one "
                "sentence starting with 'Recommended action:'.")
        text = _ask(chat, model, user, allowed)
        if text is None:
            return render_stats_only(stats, notes, "The LLM text was rejected by the number guard "
                                                   f"(zone {z.zone}); only computed tables are shown."), False
        sections.append((z, text))

    overview = "\n".join(_facts(z, stats) for z in stats.zones)
    totals = (f"Flight {stats.current_flight}: {stats.total_count} items, covered area {stats.total_area_m2:.3f} m2, "
              f"{len(stats.zones)} zones. By class: " + ", ".join(f"{c} {n}" for c, n in stats.class_totals.items()) + ".")
    context = "\n\n".join(store.query("SDG 14 SDG 15 why a ranked cleanup plan matters", k=2))
    summary = _ask(chat, model, f"CONTEXT:\n{context}\n\nFACTS:\n{totals}\n{overview}\n\n"
                                "Write a 3 to 5 sentence summary for the cleanup coordinator: overall litter "
                                "situation, which zone to clean first and why, and the link to SDG 14 and SDG 15.", allowed)
    if summary is None:
        return render_stats_only(stats, notes, "The LLM summary was rejected by the number guard; "
                                               "only computed tables are shown."), False

    parts = [_header(stats), "## Summary\n", summary + "\n", "## Per-zone statistics\n", _stats_table(stats) + "\n",
             "## Cleaning priorities\n", _priority_table(stats) + "\n"]
    for z, text in sections:
        parts.append(f"### {z.rank}. Zone {z.zone}\n\n{text}\n")
    parts.append(_method(notes))
    return "\n".join(parts), True


def write_priority_csv(stats, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "zone", "items", "covered_area_m2", "dist_to_water_m", "proximity", "score", "score_norm", "change"])
        for z in stats.zones:
            w.writerow([z.rank, z.zone, z.count, f"{z.area_m2:.4f}", "" if z.dist_to_water_m is None else z.dist_to_water_m,
                        f"{z.proximity:.4f}", f"{z.score:.6f}", f"{z.score_norm:.2f}", "" if z.change is None else z.change])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local LLM beach litter cleanup report (M3.12)")
    ap.add_argument("--detections", required=True)
    ap.add_argument("--out", default="results/llm_report.md")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--flight")
    ap.add_argument("--images", help="per-image GPS CSV (COCO input only)")
    ap.add_argument("--categories", help="COCO category id -> class JSON")
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--embed-model", default="nomic-embed-text")
    ap.add_argument("--vdb", default=str(HERE / ".vdb"))
    ap.add_argument("--no-llm", action="store_true", help="statistics + priority tables only")
    a = ap.parse_args(argv)

    res = load_detections(a.detections, images=a.images, categories=a.categories)
    notes = [f"{len(res.detections)} valid detections read from `{Path(a.detections).name}`, {len(res.skipped)} rows skipped."]
    notes += [f"skipped row {i}: {why}" for i, why in res.skipped]
    for n in notes[1:]:
        print(n, file=sys.stderr)
    stats = compute(res.detections, load_config(a.config), flight=a.flight)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_priority_csv(stats, out.parent / "llm_priority.csv")
    rc = 0
    if a.no_llm:
        md = render_stats_only(stats, notes)
    else:
        try:
            store = build(stats, HERE / "kb", a.vdb, embed_model=a.embed_model)
            md, ok = build_report(stats, store, model=a.model, notes=notes)
            rc = 0 if ok else 2
        except (requests.RequestException, KeyError) as e:
            md, rc = render_stats_only(stats, notes, f"LLM step failed ({type(e).__name__}: {e}); "
                                                     "is Ollama running with the models pulled?"), 2
    out.write_text(md, encoding="utf-8")
    print(f"wrote {out} ({'full report' if rc == 0 else 'statistics only'})")
    return rc


if __name__ == "__main__":
    sys.exit(main())

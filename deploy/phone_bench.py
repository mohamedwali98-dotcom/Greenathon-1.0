"""Benchmark a TFLite model on the phone over adb and write results/bench_phone.csv (P5).

Usage:
    python deploy/phone_bench.py --model deploy/models/best_fp16.tflite --runs 1024 --delegate gpu
    python deploy/phone_bench.py --model M.tflite --delegate gpu --from-file results/raw/bench_gpu.txt
    python deploy/phone_bench.py --model M.tflite --delegate gpu --times-file per_frame_ms.txt

TFLite `benchmark_model` only prints aggregates (count/avg/std/min/max in microseconds), never
per-run times, so p50/p95 need a per-run source (Task 2 step 4): pass `--times-file` with the
per-frame log of the benchmark APK / demo app ("<number> ms" per line). Without it, p50_ms and
p95_ms stay empty in the CSV and FPS = 1000 / avg_ms from benchmark_model.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PHONE_DIR = "/data/local/tmp"
CSV_FIELDS = [
    "model", "delegate", "threads", "runs", "warmup", "mean_ms", "std_ms", "min_ms", "max_ms",
    "p50_ms", "p95_ms", "fps", "init_ms", "peak_mem_mb", "model_mb", "fully_delegated", "timing_source", "raw",
]

_PER_RUN = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms\s*$", re.IGNORECASE)
_STAT = re.compile(r"^(?:INFO:\s*)?count=(\d+)\s+(.*)$")  # newer builds prefix "INFO: "


def read_text(path: str | Path) -> str:
    """Read a saved log whatever wrote it (PowerShell 5.1 `>` writes UTF-16 LE with a BOM)."""
    b = Path(path).read_bytes()
    return b.decode("utf-16") if b[:2] in (b"\xff\xfe", b"\xfe\xff") else b.decode("utf-8-sig", errors="replace")


def latency_stats(ms: list[float]) -> dict:
    """p50/p95/mean in ms and FPS = 1000 / mean_ms (Appendix A maths)."""
    a = np.asarray(ms, dtype=float)
    mean = float(a.mean())
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "mean_ms": mean,
        "fps": 1000 / mean,
    }


def parse_times(text: str) -> list[float]:
    """Per-run latencies in ms: every line that ends in '<number> ms' (per-frame logger format)."""
    out = [float(m.group(1)) for line in text.splitlines() if (m := _PER_RUN.search(line.strip()))]
    if not out:
        raise ValueError(
            "no per-run times found (lines ending in '<number> ms'); benchmark_model prints only "
            "aggregates - use parse_summary(), or pass a per-frame log via --times-file"
        )
    return out


def _num(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def parse_summary(text: str) -> dict:
    """Aggregates from TFLite benchmark_model stdout (times converted from us to ms)."""
    stats = [m for line in text.splitlines() if (m := _STAT.match(line.strip()))]
    if not stats:
        raise ValueError("no 'count=... avg=...' line: not benchmark_model output?")
    last = stats[-1]  # the timed block comes after the warm-up block
    kv = dict(re.findall(r"(\w+)=([-0-9.eE]+)", last.group(2)))
    s = {"count": int(last.group(1))}
    for k in ("avg", "std", "min", "max", "first", "curr", "p50", "median", "p95"):
        if k in kv:
            s[f"{k}_ms"] = float(kv[k]) / 1000
    init_us = _num(r"Init:\s*([0-9.]+)", text)
    s["init_ms"] = init_us / 1000 if init_us is not None else _num(r"Initialized session in ([0-9.]+)ms", text)
    s["peak_mem_mb"] = _num(r"Overall peak memory footprint \(MB\)[^:]*:\s*([0-9.]+)", text)
    s["model_mb"] = _num(r"model file size \(MB\):\s*([0-9.]+)", text)
    fully = "will be completely executed by the delegate" in text
    gpu_used = ("GPU delegate" in text or "TfLiteGpuDelegate" in text) and "will not be executed by the delegate" not in text
    s["delegate"] = "gpu" if gpu_used else "cpu"
    s["fully_delegated"] = fully
    return s


def run_on_phone(model: Path, delegate: str, runs: int, warmup: int, threads: int) -> str:
    """Push the model and run benchmark_model once (model loaded once, `runs` timed inferences)."""
    remote = f"{PHONE_DIR}/{model.name}"
    subprocess.run(["adb", "push", str(model), remote], check=True)
    cmd = [
        "adb", "shell", f"{PHONE_DIR}/benchmark_model", f"--graph={remote}",
        f"--use_gpu={'true' if delegate == 'gpu' else 'false'}", f"--num_threads={threads}",
        f"--num_runs={runs}", f"--warmup_runs={warmup}", "--max_secs=900",
        "--report_peak_memory_footprint=true",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout + r.stderr


def append_row(row: dict, path: Path = REPO / "results" / "bench_phone.csv") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local .tflite file")
    ap.add_argument("--runs", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--delegate", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--from-file", help="parse a saved benchmark_model output instead of running adb")
    ap.add_argument("--times-file", help="per-run log ('<number> ms' per line) for p50/p95")
    a = ap.parse_args()

    model = Path(a.model)
    if a.from_file:
        raw_path, text = Path(a.from_file), read_text(a.from_file)
    else:
        text = run_on_phone(model, a.delegate, a.runs, a.warmup, a.threads)
        raw_path = REPO / "results" / "raw" / f"bench_{model.stem}_{a.delegate}.txt"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(text)
    s = parse_summary(text)
    if s["delegate"] != a.delegate:
        print(f"WARNING: asked for {a.delegate} but the log says {s['delegate']} ran (delegate fallback?)")
    row = {
        "model": model.name, "delegate": s["delegate"], "threads": a.threads, "runs": s["count"],
        "warmup": a.warmup, "mean_ms": s.get("avg_ms"), "std_ms": s.get("std_ms"), "min_ms": s.get("min_ms"),
        "max_ms": s.get("max_ms"), "fps": 1000 / s["avg_ms"], "init_ms": s["init_ms"],
        "peak_mem_mb": s["peak_mem_mb"], "model_mb": s["model_mb"] or round(model.stat().st_size / 1e6, 3),
        "fully_delegated": s["fully_delegated"], "timing_source": "benchmark_model avg", "raw": str(raw_path),
    }
    if a.times_file:
        ms = parse_times(read_text(a.times_file))
        row.update(latency_stats(ms), runs=len(ms), std_ms=float(np.std(ms)), min_ms=min(ms), max_ms=max(ms),
                   timing_source=f"per-run {a.times_file}")  # all timing columns from one source
    elif "median_ms" in s and "p95_ms" in s:  # newer benchmark_model prints per-run percentiles itself
        row.update(p50_ms=s["median_ms"], p95_ms=s["p95_ms"], timing_source="benchmark_model avg/median/p95")
    else:
        print("NOTE: no --times-file -> p50_ms/p95_ms left empty (benchmark_model has no per-run times)")
    print(append_row(row))
    print(row)


if __name__ == "__main__":
    main()

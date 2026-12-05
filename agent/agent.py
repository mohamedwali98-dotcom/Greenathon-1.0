"""P6 agent (Python fallback for n8n): run the (ablation row × seed) queue, log every run,
then rebuild tables/p3_ablation.csv and the Pareto front.

    python agent/agent.py --queue agent/queue.yaml
    python agent/agent.py --no-post          # runs only (n8n calls the two builders itself)

A run whose results/<exp>_s<seed>.json already exists is skipped, so the agent can be
re-started at any time. Each run's stdout/stderr goes to agent/logs/<exp>_s<seed>.log and
one JSON line per run to agent/logs/agent_log.jsonl.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

import make_ablation
import pareto

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CMD = '"{python}" train/run_exp.py --exp {exp} --seed {seed}'


def load_queue(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [(str(row["exp"]), int(seed)) for row in data.get("rows", []) for seed in row["seeds"]]


def build_command(template, exp, seed):
    """Split first, then fill each token, so quoted paths with spaces stay one argument."""
    return [tok.format(exp=exp, seed=seed, python=sys.executable)
            for tok in shlex.split(template, posix=True)]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_one(exp, seed, results_dir, template, log_dir):
    out = Path(results_dir) / f"{exp}_s{seed}.json"
    cmd = build_command(template, exp, seed)
    rec = {"exp": exp, "seed": seed, "cmd": " ".join(cmd), "start": _now()}
    if out.exists():
        rec.update(end=rec["start"], seconds=0.0, exit_code=None, status="skipped")
        return rec
    t0 = time.perf_counter()
    log_file = Path(log_dir) / f"{exp}_s{seed}.log"
    try:
        with open(log_file, "w", encoding="utf-8") as fh:
            code = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
    except OSError as e:
        code = None
        log_file.write_text(f"could not start command: {e}\n", encoding="utf-8")
    rec.update(end=_now(), seconds=round(time.perf_counter() - t0, 2), exit_code=code)
    if code == 0 and out.exists():
        rec["status"] = "ok"
        result = json.loads(out.read_text(encoding="utf-8"))
        rec["params"] = result.get("params", result.get("config"))
        rec["git_hash"] = result.get("git_hash")
    else:
        rec["status"] = "failed" if code != 0 else "no_result_json"
    return rec


def run_queue(queue, results_dir, template, log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    records = []
    for exp, seed in queue:
        rec = run_one(exp, seed, results_dir, template, log_path.parent)
        print(f"[agent] {exp} seed {seed}: {rec['status']} (exit {rec['exit_code']}, {rec['seconds']} s)",
              flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        records.append(rec)
    return records


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queue", default=str(REPO / "agent" / "queue.yaml"))
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--cmd", default=DEFAULT_CMD,
                    help="run command template; {exp}, {seed}, {python} are filled per run")
    ap.add_argument("--log", default=str(REPO / "agent" / "logs" / "agent_log.jsonl"))
    ap.add_argument("--no-post", action="store_true", help="skip ablation table and Pareto")
    ap.add_argument("--ablation-out", default=str(REPO / "tables" / "p3_ablation.csv"))
    ap.add_argument("--pareto-csv", default=str(REPO / "results" / "pareto.csv"))
    ap.add_argument("--pareto-png", default=str(REPO / "figures" / "pareto.png"))
    a = ap.parse_args(argv)

    queue = load_queue(a.queue)
    lock = Path(a.log).parent / "agent.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(lock, "x") as f:  # one agent at a time (n8n schedule may fire while runs train)
            f.write(str(os.getpid()))
    except FileExistsError:
        print(f"[agent] another agent is running ({lock} exists; delete it if stale)", flush=True)
        return 0
    try:
        records = run_queue(queue, a.results, a.cmd, a.log)
    finally:
        lock.unlink()

    if not a.no_post:
        order = list(dict.fromkeys(exp for exp, _ in queue))
        make_ablation.main(["--results", a.results, "--out", a.ablation_out, "--order", ",".join(order)])
        try:
            pareto.main(["--results", a.results, "--out-csv", a.pareto_csv, "--out-png", a.pareto_png])
        except SystemExit as e:  # phone numbers not there yet: not an agent failure
            print(f"[agent] Pareto skipped: {e}", flush=True)

    return 1 if any(r["status"] in ("failed", "no_result_json") for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())

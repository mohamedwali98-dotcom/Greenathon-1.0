import csv
import json
import sys
from pathlib import Path

import agent

FAKE = str(Path(__file__).with_name("fake_run.py"))


def _cmd(results):
    return f'"{sys.executable}" "{FAKE}" --exp {{exp}} --seed {{seed}} --out "{results}"'


def _log(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_load_queue_expands_rows_and_seeds(tmp_path):
    q = tmp_path / "queue.yaml"
    q.write_text("rows:\n  - exp: R0_baseline\n    seeds: [0, 1]\n  - exp: R1_nadir\n    seeds: [0]\n")
    assert agent.load_queue(q) == [("R0_baseline", 0), ("R0_baseline", 1), ("R1_nadir", 0)]


def test_build_command_keeps_quoted_paths_with_spaces():
    cmd = agent.build_command('"C:/My Py/python.exe" train/run_exp.py --exp {exp} --seed {seed}',
                              "R0", 2)
    assert cmd == ["C:/My Py/python.exe", "train/run_exp.py", "--exp", "R0", "--seed", "2"]


def test_run_queue_runs_logs_and_writes_results(tmp_path, write_run):
    res, log = write_run.dir, tmp_path / "logs" / "agent_log.jsonl"
    recs = agent.run_queue([("R0_baseline", 0)], res, _cmd(res), log)
    assert recs[0]["status"] == "ok" and recs[0]["exit_code"] == 0
    assert (res / "R0_baseline_s0.json").exists()
    entry = _log(log)[0]
    assert entry["exp"] == "R0_baseline" and entry["seed"] == 0
    assert entry["params"] == {"epochs": 1}
    assert entry["start"] and entry["end"] and entry["seconds"] >= 0
    assert "--exp" in entry["cmd"]
    assert "trained R0_baseline" in (log.parent / "R0_baseline_s0.log").read_text()


def test_run_queue_skips_existing_results(tmp_path, write_run):
    write_run("R0_baseline", 0, 0.9)
    recs = agent.run_queue([("R0_baseline", 0)], write_run.dir, "does-not-exist {exp}",
                           tmp_path / "log.jsonl")
    assert recs[0]["status"] == "skipped"
    assert json.loads((write_run.dir / "R0_baseline_s0.json").read_text())["metrics"]["mask_map50_95"] == 0.9


def test_run_queue_failure_is_logged_and_queue_continues(tmp_path, write_run):
    res = write_run.dir
    recs = agent.run_queue([("BAD", 0), ("R1_nadir", 0)], res, _cmd(res), tmp_path / "log.jsonl")
    assert [r["status"] for r in recs] == ["failed", "ok"]
    assert recs[0]["exit_code"] == 3


def test_run_queue_missing_command_is_failed_not_crash(tmp_path, write_run):
    recs = agent.run_queue([("R0", 0)], write_run.dir, "no-such-binary-xyz --exp {exp}",
                           tmp_path / "log.jsonl")
    assert recs[0]["status"] == "failed" and recs[0]["exit_code"] is None


def test_main_runs_queue_then_builds_ablation_and_tolerates_missing_phone_csv(tmp_path, write_run):
    res = write_run.dir
    q = tmp_path / "queue.yaml"
    q.write_text("rows:\n  - exp: R1_nadir\n    seeds: [0, 1]\n  - exp: R0_baseline\n    seeds: [0, 1]\n")
    abl = tmp_path / "tables" / "p3_ablation.csv"
    code = agent.main(["--queue", str(q), "--results", str(res), "--cmd", _cmd(res),
                       "--log", str(tmp_path / "log.jsonl"), "--ablation-out", str(abl),
                       "--pareto-csv", str(tmp_path / "pareto.csv"),
                       "--pareto-png", str(tmp_path / "pareto.png")])
    assert code == 0
    with open(abl, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["exp"] for r in rows] == ["R1_nadir", "R0_baseline"]  # queue order kept
    assert not (tmp_path / "pareto.csv").exists()  # no phone CSVs yet -> skipped, not crashed


def test_main_returns_nonzero_when_a_run_failed(tmp_path, write_run):
    res = write_run.dir
    q = tmp_path / "queue.yaml"
    q.write_text("rows:\n  - exp: BAD\n    seeds: [0]\n")
    code = agent.main(["--queue", str(q), "--results", str(res), "--cmd", _cmd(res),
                       "--log", str(tmp_path / "log.jsonl"), "--no-post"])
    assert code == 1


def test_main_does_nothing_while_another_agent_holds_the_lock(tmp_path, write_run):
    res = write_run.dir
    q = tmp_path / "queue.yaml"
    q.write_text("rows:\n  - exp: R0_baseline\n    seeds: [0]\n")
    log = tmp_path / "logs" / "agent_log.jsonl"
    log.parent.mkdir()
    (log.parent / "agent.lock").write_text("1234")
    code = agent.main(["--queue", str(q), "--results", str(res), "--cmd", _cmd(res),
                       "--log", str(log), "--no-post"])
    assert code == 0
    assert not (res / "R0_baseline_s0.json").exists()


def test_main_releases_lock_after_run(tmp_path, write_run):
    res = write_run.dir
    q = tmp_path / "queue.yaml"
    q.write_text("rows:\n  - exp: R0_baseline\n    seeds: [0]\n")
    log = tmp_path / "logs" / "agent_log.jsonl"
    agent.main(["--queue", str(q), "--results", str(res), "--cmd", _cmd(res), "--log", str(log), "--no-post"])
    assert (res / "R0_baseline_s0.json").exists()
    assert not (log.parent / "agent.lock").exists()

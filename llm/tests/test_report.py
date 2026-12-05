from pathlib import Path

import requests

from llm.ingest import load_detections
from llm.priority import compute, load_config
from llm.report import build_report, main, render_stats_only, strip_thinking

LLM = Path(__file__).parents[1]
DATA = LLM / "tests" / "data"


class FakeStore:
    def query(self, text, k=4, collection="knowledge"):
        return ["Glass\nShards cut feet."]


def _stats():
    return compute(load_detections(DATA / "detections.csv").detections, load_config(LLM / "config.yaml"))


def good_chat(messages, model=None):
    return "<think>internal 12345</think>Plastic near the water dominates. Recommended action: send a crew."


def test_strip_thinking():
    assert strip_thinking("<think>a\nb</think>\n  Hello") == "Hello"
    # qwen3:4b with Ollama's reasoning parser off: no opening tag, only a closing one
    assert strip_thinking("Okay, the user wants 12 things.\n</think>\n\nHello") == "Hello"


def test_full_report_sections_and_tables():
    md, ok = build_report(_stats(), FakeStore(), chat=good_chat)
    assert ok
    for part in ("## Summary", "## Per-zone statistics", "## Cleaning priorities",
                 "| 1 | Z1 |", "Recommended action", "## Method and sources"):
        assert part in md
    assert "<think>" not in md and "12345" not in md


def test_invented_number_falls_back_to_stats_only():
    calls = []

    def bad_chat(messages, model=None):
        calls.append(messages)
        return "There are 999 bottles."

    md, ok = build_report(_stats(), FakeStore(), chat=bad_chat)
    assert not ok
    assert "999" not in md and "number guard" in md and "## Cleaning priorities" in md
    assert len(calls) == 2  # one retry naming the offending number
    assert "999" in calls[1][-1]["content"]


def test_retry_can_recover():
    n = {"calls": 0}

    def chat(messages, model=None):
        n["calls"] += 1
        return "There are 999 bottles." if n["calls"] == 1 else "Plastic dominates. Recommended action: crew."

    md, ok = build_report(_stats(), FakeStore(), chat=chat)
    assert ok and "999" not in md


def test_stats_only_has_tables_and_reason():
    md = render_stats_only(_stats(), notes=["1 row skipped"], reason="Ollama not reachable")
    assert "Ollama not reachable" in md and "| 1 | Z1 |" in md and "1 row skipped" in md


def test_cli_no_llm(tmp_path):
    out = tmp_path / "r.md"
    assert main(["--detections", str(DATA / "detections.csv"), "--out", str(out), "--no-llm"]) == 0
    assert "## Cleaning priorities" in out.read_text(encoding="utf-8")
    assert (tmp_path / "llm_priority.csv").read_text().splitlines()[0].startswith("rank,zone")


def test_cli_ollama_down_writes_stats_only_exit_2(tmp_path, monkeypatch):
    import llm.ollama as o

    def down(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(o.requests, "post", down)
    out = tmp_path / "r.md"
    rc = main(["--detections", str(DATA / "detections.csv"), "--out", str(out),
               "--vdb", str(tmp_path / "vdb")])
    assert rc == 2
    assert "LLM step failed" in out.read_text(encoding="utf-8")

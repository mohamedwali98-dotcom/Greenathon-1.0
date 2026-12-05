"""Real end-to-end run on the fixture: needs Ollama on localhost:11434 with qwen3:4b and nomic-embed-text.

Run: llm/.venv/Scripts/python -m pytest -c llm/pytest.ini -m integration
"""
from pathlib import Path

import pytest

from llm.report import main

REPO = Path(__file__).parents[2]


@pytest.mark.integration
def test_end_to_end_fixture_report():
    out = REPO / "results" / "llm_report.md"
    rc = main(["--detections", str(REPO / "llm" / "tests" / "data" / "detections.csv"), "--out", str(out)])
    md = out.read_text(encoding="utf-8")
    assert rc == 0, md
    assert "## Summary" in md and "Recommended action" in md and "| 1 | Z1 |" in md

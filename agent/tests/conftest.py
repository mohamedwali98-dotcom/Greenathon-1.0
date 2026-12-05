import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def write_run(tmp_path):
    """Write a fake run JSON results/<exp>_s<seed>.json and return its path."""
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)

    def _write(exp, seed, value=None, **extra):
        data = {"exp": exp, "seed": seed, **extra}
        if value is not None:
            data["metrics"] = {"mask_map50_95": value}
        path = results / f"{exp}_s{seed}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    _write.dir = results
    return _write

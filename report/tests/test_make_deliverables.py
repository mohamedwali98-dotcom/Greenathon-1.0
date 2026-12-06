import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_deliverables import seeds_rows  # noqa: E402


def _run(tmp, exp, seed, m):
    (tmp / f"{exp}_s{seed}.json").write_text(json.dumps(
        {"exp": exp, "seed": seed, "metrics": {"mask_map50_95": m, "coco_mask_map50_95": m - 0.5, "miou": 60.0,
                                                "val_mask_map50_95": m + 3}}))


def test_seeds_rows_one_row_per_run_then_mean_std_per_exp(tmp_path):
    _run(tmp_path, "R0_baseline", 0, 50.0)
    _run(tmp_path, "R0_baseline", 1, 52.0)
    _run(tmp_path, "R2_fmcp", 0, 51.0)
    rows = seeds_rows(tmp_path)
    per_run = [r for r in rows if r["seed"] not in ("mean", "std")]
    assert len(per_run) == 3
    mean = next(r for r in rows if r["exp"] == "R0_baseline" and r["seed"] == "mean")
    std = next(r for r in rows if r["exp"] == "R0_baseline" and r["seed"] == "std")
    assert mean["test_mask_map50_95"] == 51.0
    assert round(std["test_mask_map50_95"], 3) == 1.414  # sample std, ddof = 1
    assert not any(r["exp"] == "R2_fmcp" and r["seed"] == "std" for r in rows)  # n = 1: no std row

import csv
import math

import pytest
from scipy import stats

import make_ablation as ma


def test_ci95_uses_t_4303_for_three_seeds():
    mean, std, half = ma.ci95([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert std == pytest.approx(1.0)  # ddof=1
    assert half == pytest.approx(4.303 * 1.0 / math.sqrt(3), abs=1e-3)


def test_ci95_uses_t_2776_for_five_seeds():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    _, std, half = ma.ci95(vals)
    assert half == pytest.approx(2.776 * std / math.sqrt(5), abs=1e-3)


def test_ci95_single_value_has_no_spread():
    assert ma.ci95([0.8]) == (0.8, None, None)


def test_load_runs_reads_exp_seed_and_metric(write_run):
    write_run("R0_baseline", 0, 0.80, git_hash="abc")
    (write_run.dir / "bench_phone.csv").write_text("x\n")
    (write_run.dir / "notes.json").write_text("{}")
    runs = ma.load_runs(write_run.dir)
    assert len(runs) == 1
    assert runs[0]["exp"] == "R0_baseline" and runs[0]["seed"] == 0
    assert ma.get_metric(runs[0], "metrics.mask_map50_95") == 0.80


def test_load_runs_falls_back_to_filename_for_exp_and_seed(write_run):
    p = write_run.dir / "R1_nadir_s2.json"
    p.write_text('{"metrics": {"mask_map50_95": 0.7}}')
    runs = ma.load_runs(write_run.dir)
    assert (runs[0]["exp"], runs[0]["seed"]) == ("R1_nadir", 2)


def test_get_metric_missing_returns_none():
    assert ma.get_metric({"exp": "x"}, "metrics.mask_map50_95") is None
    assert ma.get_metric({"metrics": {"miou": 1}}, "metrics.mask_map50_95") is None


def _fixture_runs(write_run):
    for s, v in enumerate([0.80, 0.81, 0.79]):
        write_run("R0_baseline", s, v)
    for s, v in enumerate([0.84, 0.85, 0.86]):
        write_run("R1_nadir", s, v)
    write_run("R2_fmcp", 0, 0.87)
    write_run("R2_fmcp", 1)  # crashed run: no metrics -> ignored
    return ma.load_runs(write_run.dir)


def test_build_ablation_stats_and_welch(write_run):
    rows = {r["exp"]: r for r in ma.build_ablation(_fixture_runs(write_run))}
    r1 = rows["R1_nadir"]
    assert r1["n"] == 3 and r1["seeds"] == "0;1;2"
    assert r1["mean"] == pytest.approx(0.85)
    assert r1["std"] == pytest.approx(0.01)
    assert r1["delta_vs_baseline"] == pytest.approx(0.05)
    p = stats.ttest_ind([0.84, 0.85, 0.86], [0.80, 0.81, 0.79], equal_var=False).pvalue
    assert r1["p_welch_vs_baseline"] == pytest.approx(p)
    assert r1["ci95_low"] == pytest.approx(0.85 - 4.303 * 0.01 / math.sqrt(3), abs=1e-4)


def test_build_ablation_baseline_row_and_single_seed_row(write_run):
    rows = {r["exp"]: r for r in ma.build_ablation(_fixture_runs(write_run))}
    assert rows["R0_baseline"]["delta_vs_baseline"] == 0.0
    assert rows["R0_baseline"]["p_welch_vs_baseline"] is None
    r2 = rows["R2_fmcp"]
    assert r2["n"] == 1 and r2["std"] is None and r2["p_welch_vs_baseline"] is None
    assert r2["delta_vs_prev"] == pytest.approx(0.87 - 0.85)


def test_build_ablation_respects_order_and_baseline(write_run):
    rows = ma.build_ablation(_fixture_runs(write_run), baseline="R1_nadir",
                             order=["R1_nadir", "R0_baseline"])
    assert [r["exp"] for r in rows] == ["R1_nadir", "R0_baseline", "R2_fmcp"]
    assert rows[1]["delta_vs_baseline"] == pytest.approx(-0.05)
    assert rows[0]["delta_vs_prev"] is None


def test_main_writes_csv(write_run, tmp_path):
    _fixture_runs(write_run)
    out = tmp_path / "tables" / "p3_ablation.csv"
    ma.main(["--results", str(write_run.dir), "--out", str(out)])
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["exp"] for r in rows] == ["R0_baseline", "R1_nadir", "R2_fmcp"]
    assert list(rows[0].keys()) == ma.COLUMNS
    assert rows[2]["std"] == ""

import csv

import pytest

import pareto


def test_pareto_mask_appendix_a_case():
    k = pareto.pareto_mask([0.80, 0.82, 0.78, 0.82], [100, 150, 120, 140], [0.8, 1.0, 0.9, 1.0])
    assert k.tolist() == [True, False, False, True]


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_join_matches_on_exp_and_variant():
    acc = {"R0": 0.80, "R3": 0.84}
    bench = [{"exp": "R0", "variant": "fp16", "p50_ms": "100", "p95_ms": "120", "fps": "10"},
             {"exp": "R3", "variant": "fp16", "p50_ms": "110", "p95_ms": "130", "fps": "9"},
             {"exp": "R3", "variant": "int8", "p50_ms": "60", "p95_ms": "70", "fps": "16"},
             {"exp": "R9", "variant": "fp16", "p50_ms": "50", "p95_ms": "60", "fps": "20"}]
    energy = [{"exp": "R0", "variant": "fp16", "J_per_img": "0.5", "fps_per_W": "2"},
              {"exp": "R3", "variant": "fp16", "J_per_img": "0.6", "fps_per_W": "1.8"}]
    pts = pareto.join(acc, bench, energy)
    # R3/int8 has no energy, R9 has no accuracy -> dropped
    assert [(p["exp"], p["variant"]) for p in pts] == [("R0", "fp16"), ("R3", "fp16")]
    assert pts[1]["acc"] == 0.84 and pts[1]["p50_ms"] == 110.0 and pts[1]["J_per_img"] == 0.6


def test_join_without_variant_column():
    pts = pareto.join({"R0": 0.8}, [{"exp": "R0", "p50_ms": "100"}],
                      [{"exp": "R0", "J_per_img": "0.5"}])
    assert pts[0]["variant"] == "" and pts[0]["fps"] is None


def test_main_writes_csv_and_png(write_run, tmp_path):
    for s, v in enumerate([0.80, 0.82]):
        write_run("R0_baseline", s, v)
    write_run("R3_distill", 0, 0.85)
    write_run("R4_slow", 0, 0.83)
    res = write_run.dir
    _write_csv(res / "bench_phone.csv", ["exp", "p50_ms", "p95_ms", "fps"],
               [["R0_baseline", 100, 120, 10], ["R3_distill", 105, 125, 9.5],
                ["R4_slow", 200, 240, 5]])
    _write_csv(res / "energy_phone.csv", ["exp", "J_per_img", "fps_per_W"],
               [["R0_baseline", 0.5, 2.0], ["R3_distill", 0.52, 1.9], ["R4_slow", 1.0, 1.0]])
    out_csv, out_png = tmp_path / "out" / "pareto.csv", tmp_path / "fig" / "pareto.png"
    pareto.main(["--results", str(res), "--out-csv", str(out_csv), "--out-png", str(out_png)])
    with open(out_csv, newline="") as f:
        rows = {r["exp"]: r for r in csv.DictReader(f)}
    assert float(rows["R0_baseline"]["acc"]) == pytest.approx(0.81)
    assert rows["R0_baseline"]["pareto"] == "True"
    assert rows["R3_distill"]["pareto"] == "True"
    assert rows["R4_slow"]["pareto"] == "False"
    assert out_png.stat().st_size > 1000


def test_main_missing_board_csv_exits_with_message(write_run, tmp_path):
    write_run("R0_baseline", 0, 0.8)
    out_csv = tmp_path / "pareto.csv"
    with pytest.raises(SystemExit, match="bench_phone.csv"):
        pareto.main(["--results", str(write_run.dir), "--out-csv", str(out_csv),
                     "--out-png", str(tmp_path / "p.png")])
    assert not out_csv.exists()


def test_main_board_csv_without_exp_column_exits(write_run, tmp_path):
    write_run("R0_baseline", 0, 0.8)
    _write_csv(write_run.dir / "bench_phone.csv", ["p50_ms"], [[100]])
    _write_csv(write_run.dir / "energy_phone.csv", ["exp", "J_per_img"], [["R0_baseline", 1]])
    with pytest.raises(SystemExit, match="exp"):
        pareto.main(["--results", str(write_run.dir), "--out-csv", str(tmp_path / "a.csv"),
                     "--out-png", str(tmp_path / "p.png")])

from pathlib import Path

import pytest

from phone_bench import latency_stats, parse_summary, parse_times

SAMPLE = Path(__file__).parent / "data" / "bench_sample.txt"


def test_latency_stats_percentiles():
    s = latency_stats([100.0] * 95 + [200.0] * 5)
    assert s["p50_ms"] == 100.0
    assert 100.0 <= s["p95_ms"] <= 200.0
    assert s["mean_ms"] == pytest.approx(105.0)
    assert s["fps"] == 1000 / s["mean_ms"]


def test_parse_times_per_run_lines():
    text = "INFO: start\nrun 0: 21.5 ms\nrun 1: 20.0 ms\n19.25 ms\nframe 3 took 22 ms\nsummary 99\n"
    assert parse_times(text) == [21.5, 20.0, 19.25, 22.0]


def test_parse_times_from_sample():
    # benchmark_model only prints aggregates (count/avg/std/min/max), never per-run times.
    with pytest.raises(ValueError, match="per-run"):
        parse_times(SAMPLE.read_text())


def test_parse_summary_from_sample():
    # real run: Redmi Note 14 Pro+ (SM7635), R4_final best_fp16.tflite, GPU, 300 runs (lines prefixed "INFO: ")
    s = parse_summary(SAMPLE.read_text())
    assert s["count"] == 300  # the timed block, not the warm-up block
    assert s["avg_ms"] == pytest.approx(82.0554)
    assert s["std_ms"] == pytest.approx(2.820)
    assert s["min_ms"] == pytest.approx(77.624) and s["max_ms"] == pytest.approx(94.483)
    assert s["median_ms"] == pytest.approx(81.416) and s["p95_ms"] == pytest.approx(87.833)
    assert s["init_ms"] == pytest.approx(2414.409)
    assert s["peak_mem_mb"] == pytest.approx(116.559)
    assert s["model_mb"] == pytest.approx(5.865)
    assert s["delegate"] == "gpu" and s["fully_delegated"] is True


def test_parse_summary_cpu_fallback_detected():
    text = "Use gpu: [1]\nINFO: Created TensorFlow Lite delegate for GPU.\n" \
           "Though GPU delegate is explicitly applied, the model graph will not be executed by the delegate.\n" \
           "count=10 first=1 curr=1 min=1000 max=3000 avg=2000 std=1\n"
    s = parse_summary(text)
    assert s["delegate"] == "cpu" and s["fully_delegated"] is False
    assert s["avg_ms"] == 2.0


def test_read_text_handles_powershell_utf16(tmp_path):
    from phone_bench import read_text

    f = tmp_path / "bench_gpu.txt"
    f.write_bytes(SAMPLE.read_text().encode("utf-16"))  # Windows PowerShell 5.1 `>` writes UTF-16 LE + BOM
    assert parse_summary(read_text(f))["count"] == 300
    f.write_bytes(b"\xef\xbb\xbf" + b"run 0: 5 ms\n")  # UTF-8 with BOM
    assert parse_times(read_text(f)) == [5.0]

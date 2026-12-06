from pathlib import Path

import pytest

from export_phone import export_all, model_complexity

WEIGHTS = str(Path(__file__).resolve().parents[2] / "train" / "weights" / "yolo11n-seg.pt")


def test_model_complexity_keys():
    c = model_complexity(WEIGHTS)
    for k in ("params", "gflops", "macs_g", "size_mb"):
        assert k in c
    assert c["macs_g"] == c["gflops"] / 2
    assert 2.5e6 < c["params"] < 3.5e6
    assert c["size_mb"] > 1


@pytest.mark.slow
def test_export_all_creates_files(tmp_path):
    paths = export_all(WEIGHTS, "coco8-seg.yaml", str(tmp_path))
    assert set(paths) == {"fp32_pt", "tflite_fp16", "tflite_int8"}
    for p in paths.values():
        assert Path(p).exists(), p
        assert Path(p).stat().st_size > 1e6, p
    assert paths["tflite_fp16"].endswith(".tflite") and paths["tflite_int8"].endswith(".tflite")

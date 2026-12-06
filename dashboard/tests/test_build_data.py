import json
from pathlib import Path

from dashboard.build_data import build_mission, build_results
from detectors import GroundTruthDetector
from fly_mission import MissionConfig
from make_world import build_world, write_synthetic_dataset

ROOT = Path(__file__).resolve().parents[2]
TABLES = ["bench_phone", "sim_mission", "sim_zone_density", "llm_priority", "gazebo_metrics",
          "multiarch", "seeds_test", "quant_loss", "model_complexity", "model_complexity_rayen_f1"]


def test_build_results_has_all_tables():
    res = build_results(ROOT / "results")
    for k in TABLES + ["runs", "int8_full_check"]:
        assert k in res, k
    assert isinstance(res["bench_phone"][0]["fps"], float)
    assert "R4_fmcp_long_s0" in res["runs"]


def test_build_mission_shape_mock(tmp_path):
    img_dir, coco = write_synthetic_dataset(tmp_path, n_images=8)
    world = build_world(img_dir, coco, cols=4)
    cfg = MissionConfig(alt=5, seed=0)
    mission = build_mission(world, cfg, GroundTruthDetector(world, cfg.cam, seed=0))
    ts = [f["t"] for f in mission["frames"]]
    assert ts and ts == sorted(ts)
    n = len(world.classes)
    assert all(d["cls"] in range(n) for f in mission["frames"] for d in f["dets"])
    assert 0 <= mission["match"]["recall"] <= 1
    assert mission["footprint_m"][0] > 0 and mission["alt"] == 5
    assert mission["seed"] == cfg.seed
    json.dumps(mission)

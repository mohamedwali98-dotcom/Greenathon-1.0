import csv

import pytest

from detectors import GroundTruthDetector
from fly_mission import MissionConfig
from make_world import build_world, write_synthetic_dataset
from run_demo import main, run_mission


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    img_dir, coco = write_synthetic_dataset(d, n_images=6, size=640, seed=3)
    return build_world(img_dir, coco, cols=3, world_gsd=0.01)


def test_noisy_mission_recovers_most_objects(world):
    cfg = MissionConfig(alt=5.0, seed=0)
    row, run = run_mission(world, cfg, GroundTruthDetector(world, cfg.cam, recall=0.9, seed=0),
                           name="5m", radius=1.5, n_zones=3, board_fps=8.0, board_watts=4.0)
    n_gt = len(world.objects)
    assert row["n_gt"] == n_gt
    assert row["tp"] >= 0.7 * n_gt                   # objects found despite GPS error
    assert row["loc_err_mean_m"] < 2.0
    assert row["rt_margin"] == pytest.approx(8.0 / row["fps_needed"])
    for c in world.classes:                          # per-class count columns exist
        assert f"n_pred_{c}" in row and f"n_gt_{c}" in row


def test_demo_cli_writes_csv_and_figure(tmp_path):
    csv_path, fig_path = tmp_path / "sim_mission.csv", tmp_path / "sim_litter_map.png"
    main(["--synthetic", "4", "--cols", "2", "--altitudes", "5", "10", "--swarm", "2",
          "--csv", str(csv_path), "--fig", str(fig_path), "--zones-csv", str(tmp_path / "z.csv")])
    rows = list(csv.DictReader(csv_path.open()))
    assert [r["run"] for r in rows] == ["alt5m_x1", "alt10m_x1", "alt5m_x2"]
    assert fig_path.stat().st_size > 10_000
    zones = list(csv.DictReader((tmp_path / "z.csv").open()))
    assert {"run", "zone", "class", "gt_per_100m2", "pred_per_100m2"} <= set(zones[0])

import numpy as np
import pytest

from detectors import Detection
from fly_mission import FrameRecord, MissionConfig, MissionLog
from geo import Camera, Pose, local_to_wgs84
from litter_map import (dedupe, georeference, match_label, match_to_truth, survey_metrics,
                        zone_density)
from make_world import World

CLASSES = ["Cardboard", "Glass", "Plastic"]


def _world():
    return World(np.zeros((1000, 2000, 3), np.uint8), 0.01, CLASSES, [])


def _log(records, area=200.0, duration=10.0):
    return MissionLog(MissionConfig(), records, area, duration, 20.0, fps_needed=1.25)


def test_match_label_by_prefix_case_insensitive():
    assert match_label("Cardboar", CLASSES) == 0     # Roboflow typo
    assert match_label("plastic", CLASSES) == 2
    assert match_label("Rubber", CLASSES) == -1


def test_georeference_uses_telemetry_pose_and_yaw():
    pose = Pose(e=10.0, n=-5.0, alt=5.0, yaw_deg=90.0)  # heading east
    rec = FrameRecord(0, 0.0, pose, pose, [Detection("Glass", 0.9, 320.0, 220.0)], 0.01)
    pts = georeference(_log([rec]), _world())
    assert len(pts) == 1
    p = pts[0]
    assert (p["e"], p["n"]) == (pytest.approx(11.0), pytest.approx(-5.0))  # 1 m ahead = east
    lat, lon = local_to_wgs84(11.0, -5.0, 35.241, 11.1415)
    assert (p["lat"], p["lon"]) == (pytest.approx(lat), pytest.approx(lon))
    assert p["cls"] == 1


def _pt(cls, e, n, score=0.9):
    return {"cls": cls, "e": e, "n": n, "score": score}


def test_two_views_of_one_object_become_one():
    out = dedupe([_pt(2, 5.0, -5.0), _pt(2, 5.3, -5.1, 0.8)], radius=1.0)
    assert len(out) == 1
    assert out[0]["n_views"] == 2
    assert out[0]["e"] == pytest.approx(5.15)


def test_two_objects_three_metres_apart_stay_two():
    assert len(dedupe([_pt(2, 5.0, -5.0), _pt(2, 8.0, -5.0)], radius=1.0)) == 2


def test_same_place_different_class_stays_two():
    assert len(dedupe([_pt(2, 5.0, -5.0), _pt(1, 5.0, -5.0)], radius=1.0)) == 2


def test_chain_of_views_merges_to_one_object():
    # three views of one object drifting with GPS error, each within radius of the running mean
    out = dedupe([_pt(0, 0.0, 0.0), _pt(0, 0.7, 0.0), _pt(0, 1.2, 0.0)], radius=1.0)
    assert len(out) == 1 and out[0]["n_views"] == 3


def test_match_to_truth_counts_tp_fp_fn_and_error():
    gt = [{"cls": 2, "e": 5.0, "n": -5.0}, {"cls": 1, "e": 20.0, "n": -5.0}]
    pred = [{"cls": 2, "e": 5.6, "n": -5.8}, {"cls": 2, "e": 40.0, "n": -5.0}]
    m = match_to_truth(gt, pred, radius=1.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["loc_err_m"] == [pytest.approx(1.0)]


def test_zone_density_per_class_per_100m2():
    rect = (0.0, -10.0, 20.0, 0.0)           # two 10x10 zones = 100 m^2 each
    pts = [_pt(2, 1.0, -1.0), _pt(2, 2.0, -1.0), _pt(0, 15.0, -3.0)]
    d = zone_density(pts, rect, n_zones=2, n_classes=3)
    assert d.shape == (2, 3)
    assert d[0].tolist() == [0.0, 0.0, 2.0]
    assert d[1].tolist() == [1.0, 0.0, 0.0]


def test_survey_metrics_real_time_margin_and_energy():
    recs = [FrameRecord(0, float(i), None, None, [], 0.05) for i in range(100)]
    s = survey_metrics(_log(recs, area=200.0), board_fps=5.0, board_watts=4.0)
    assert s["fps_needed"] == pytest.approx(1.25)
    assert s["rt_margin"] == pytest.approx(4.0)            # 5 / 1.25
    assert s["J_per_img"] == pytest.approx(0.8)            # 4 W / 5 FPS
    assert s["J_per_m2"] == pytest.approx(0.8 * 100 / 200)
    s2 = survey_metrics(_log(recs), board_fps=None, board_watts=None)
    assert s2["fps_achieved"] == pytest.approx(20.0)       # 1 / 0.05 s measured
    assert np.isnan(s2["J_per_m2"])

import numpy as np
import pytest

from detectors import Detection, GroundTruthDetector
from fly_mission import MissionConfig, fly, plan_lawnmower, render_frame, split_strips
from geo import Camera, Pose, footprint_m, gsd_m, local_to_pixel, pixel_to_local
from make_world import World

CAM = Camera()


def _world(objects=(), w=2000, h=1000, gsd=0.01):
    raster = np.full((h, w, 3), 180, np.uint8)
    for o in objects:
        c, r = int(o["e"] / gsd), int(-o["n"] / gsd)
        raster[r - 5:r + 5, c - 5:c + 5] = (0, 0, 255)
    return World(raster, gsd, ["Plastic"], list(objects))


def test_lawnmower_line_spacing_respects_side_overlap():
    rect = (0.0, -10.0, 20.0, 0.0)
    poses = plan_lawnmower(rect, alt=5.0, cam=CAM, side=0.60, front=0.75)
    fw, fh = footprint_m(5.0, CAM)
    lines = sorted({round(p.n, 6) for p in poses}, reverse=True)
    gaps = -np.diff(lines)
    assert len(lines) >= 2
    assert np.all(gaps <= fw * (1 - 0.60) + 1e-9)
    # coverage: first/last line footprint reaches the rectangle edges
    assert lines[0] + fw / 2 >= 0.0 - 1e-9 and lines[-1] - fw / 2 <= -10.0 + 1e-9


def test_lawnmower_photo_spacing_respects_front_overlap():
    poses = plan_lawnmower((0.0, -10.0, 20.0, 0.0), alt=5.0, cam=CAM, side=0.60, front=0.75)
    _, fh = footprint_m(5.0, CAM)
    first_line = [p for p in poses if p.n == poses[0].n]
    es = sorted(p.e for p in first_line)
    assert np.all(np.diff(es) <= fh * (1 - 0.75) + 1e-9)
    assert es[0] - fh / 2 <= 0.0 + 1e-9 and es[-1] + fh / 2 >= 20.0 - 1e-9


def test_lawnmower_alternates_heading_and_is_nadir_along_track():
    poses = plan_lawnmower((0.0, -10.0, 20.0, 0.0), alt=5.0, cam=CAM, side=0.6, front=0.75)
    yaws = []
    for p in poses:
        if not yaws or yaws[-1][0] != p.n:
            yaws.append((p.n, p.yaw_deg))
    assert [y for _, y in yaws[:2]] == [90.0, 270.0]


def test_area_smaller_than_footprint_gives_one_centred_frame():
    poses = plan_lawnmower((0.0, -1.0, 1.0, 0.0), alt=10.0, cam=CAM, side=0.6, front=0.75)
    assert len(poses) == 1
    assert (poses[0].e, poses[0].n) == (pytest.approx(0.5), pytest.approx(-0.5))


def test_split_strips_cover_area_without_gaps():
    strips = split_strips((0.0, -12.0, 30.0, 0.0), 3)
    assert len(strips) == 3
    assert strips[0][3] == 0.0 and strips[-1][1] == -12.0
    for a, b in zip(strips, strips[1:]):
        assert a[1] == pytest.approx(b[3])
        assert (a[0], a[2]) == (0.0, 30.0)


def test_rendered_object_appears_where_geometry_says():
    obj = {"id": 1, "cls": 0, "e": 7.0, "n": -4.0, "size_m": 0.1}
    w = _world([obj])
    pose = Pose(e=8.0, n=-3.5, alt=5.0, yaw_deg=33.0)
    frame = render_frame(w, pose, CAM)
    u, v = local_to_pixel(obj["e"], obj["n"], pose, CAM)
    assert tuple(frame[int(v), int(u)]) == (0, 0, 255)
    # a pixel 1 m away is plain sand
    u2, v2 = local_to_pixel(obj["e"] + 1.0, obj["n"], pose, CAM)
    assert tuple(frame[int(v2), int(u2)]) == (180, 180, 180)


def test_outside_world_renders_black():
    frame = render_frame(_world(), Pose(e=-50.0, n=50.0, alt=5.0, yaw_deg=0.0), CAM)
    assert frame.max() == 0


def test_gt_detector_sees_only_objects_in_frame_and_big_enough():
    objs = [{"id": 1, "cls": 0, "e": 5.0, "n": -5.0, "size_m": 0.10},   # in view, 10 px
            {"id": 2, "cls": 0, "e": 15.0, "n": -5.0, "size_m": 0.10},  # out of view
            {"id": 3, "cls": 0, "e": 6.0, "n": -5.0, "size_m": 0.02}]   # 2 px: too small
    w = _world(objs)
    det = GroundTruthDetector(w, CAM, recall=1.0, px_sigma=0.0, min_px=4)
    pose = Pose(e=5.0, n=-5.0, alt=5.0, yaw_deg=0.0)
    out = det.detect(np.zeros((640, 640, 3), np.uint8), truth=pose)
    assert len(out) == 1 and isinstance(out[0], Detection)
    assert out[0].label == "Plastic"
    assert (out[0].u, out[0].v) == (pytest.approx(320.0), pytest.approx(320.0))


def test_fly_without_noise_georeferences_exactly():
    obj = {"id": 1, "cls": 0, "e": 10.0, "n": -5.0, "size_m": 0.1}
    w = _world([obj])
    cfg = MissionConfig(alt=5.0, gps_sigma_h=0.0, gps_sigma_v=0.0, alt_jitter=0.0,
                        yaw_jitter_deg=0.0, yaw_noise_deg=0.0, exposure_s=0.0, seed=0)
    log = fly(w, cfg, GroundTruthDetector(w, CAM, recall=1.0, px_sigma=0.0))
    hits = [(r, d) for r in log.frames for d in r.detections]
    assert len(hits) > 1                      # overlap: seen in several frames
    for r, d in hits:
        e, n = pixel_to_local(d.u, d.v, r.tel_pose, CAM)
        assert (e, n) == (pytest.approx(10.0, abs=1e-6), pytest.approx(-5.0, abs=1e-6))


def test_fly_speed_cap_and_swarm_frames_per_drone():
    w = _world()
    with pytest.raises(ValueError):
        fly(w, MissionConfig(speed=2.5), GroundTruthDetector(w, CAM))
    log = fly(w, MissionConfig(alt=5.0, n_drones=3), GroundTruthDetector(w, CAM))
    assert {r.drone for r in log.frames} == {0, 1, 2}


def test_gps_error_is_bounded_and_correlated():
    w = _world()
    log = fly(w, MissionConfig(alt=3.0, seed=1), GroundTruthDetector(w, CAM))
    err = np.array([[r.tel_pose.e - r.true_pose.e, r.tel_pose.n - r.true_pose.n] for r in log.frames])
    assert np.percentile(np.hypot(*err.T), 95) < 2.5
    # consecutive frames have similar error (Gauss-Markov, not white noise)
    assert np.mean(np.hypot(*np.diff(err, axis=0).T)) < 0.3


def test_mock_detector_can_report_a_board_latency():
    w = _world()
    log = fly(w, MissionConfig(alt=7.0), GroundTruthDetector(w, CAM, latency_s=0.125))
    assert {r.infer_s for r in log.frames} == {0.125}

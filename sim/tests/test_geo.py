import math

import numpy as np
import pytest

from geo import (Camera, Pose, footprint_m, gsd_m, local_to_pixel, local_to_wgs84,
                 pixel_to_local, spacing_m, wgs84_to_local)

CAM = Camera(sensor_width_mm=6.4, focal_mm=5.0, image_w=640, image_h=640)


def test_gsd_formula_h_times_sensor_over_width_times_focal():
    # GSD = H * sensor_width / (image_width * f) = 5 * 6.4 / (640 * 5.0) m
    assert gsd_m(5.0, CAM) == pytest.approx(0.01)
    assert gsd_m(3.0, CAM) == pytest.approx(0.006)
    assert gsd_m(10.0, CAM) == pytest.approx(0.02)


def test_footprint_is_gsd_times_pixels():
    w, h = footprint_m(5.0, CAM)
    assert (w, h) == (pytest.approx(6.4), pytest.approx(6.4))


def test_spacing_honours_overlap():
    # 60 % side overlap on a 6.4 m footprint -> lines 2.56 m apart
    assert spacing_m(6.4, 0.60) == pytest.approx(2.56)
    # 75 % front overlap -> photos 1.6 m apart
    assert spacing_m(6.4, 0.75) == pytest.approx(1.6)


def test_pixel_centre_maps_to_drone_position():
    pose = Pose(e=10.0, n=-4.0, alt=5.0, yaw_deg=37.0)
    e, n = pixel_to_local(320, 320, pose, CAM)
    assert (e, n) == (pytest.approx(10.0), pytest.approx(-4.0))


def test_yaw0_image_up_is_north_and_right_is_east():
    pose = Pose(e=0.0, n=0.0, alt=5.0, yaw_deg=0.0)
    e, n = pixel_to_local(320, 220, pose, CAM)      # 100 px up = 1 m forward
    assert (e, n) == (pytest.approx(0.0), pytest.approx(1.0))
    e, n = pixel_to_local(420, 320, pose, CAM)      # 100 px right
    assert (e, n) == (pytest.approx(1.0), pytest.approx(0.0))


def test_yaw90_heading_east_image_up_is_east_and_right_is_south():
    pose = Pose(e=0.0, n=0.0, alt=5.0, yaw_deg=90.0)
    e, n = pixel_to_local(320, 220, pose, CAM)
    assert (e, n) == (pytest.approx(1.0), pytest.approx(0.0, abs=1e-12))
    e, n = pixel_to_local(420, 320, pose, CAM)
    assert (e, n) == (pytest.approx(0.0, abs=1e-12), pytest.approx(-1.0))


@pytest.mark.parametrize("yaw", [0.0, 33.0, 90.0, 180.0, 271.5])
def test_pixel_local_round_trip(yaw):
    pose = Pose(e=3.0, n=7.0, alt=6.0, yaw_deg=yaw)
    u, v = np.array([10.0, 600.0, 320.0]), np.array([50.0, 400.0, 639.0])
    e, n = pixel_to_local(u, v, pose, CAM)
    u2, v2 = local_to_pixel(e, n, pose, CAM)
    np.testing.assert_allclose(u2, u, atol=1e-9)
    np.testing.assert_allclose(v2, v, atol=1e-9)


def test_one_metre_north_is_one_over_111319_degrees():
    lat, lon = local_to_wgs84(0.0, 1.0, 35.241, 11.1415)
    assert lat - 35.241 == pytest.approx(1 / 111319.49, rel=1e-6)
    assert lon == pytest.approx(11.1415)


def test_one_metre_east_scales_with_cos_lat():
    lat, lon = local_to_wgs84(1.0, 0.0, 35.241, 11.1415)
    assert (lon - 11.1415) == pytest.approx(1 / (111319.49 * math.cos(math.radians(35.241))), rel=1e-6)


def test_wgs84_round_trip():
    lat, lon = local_to_wgs84(123.4, -56.7, 35.241, 11.1415)
    e, n = wgs84_to_local(lat, lon, 35.241, 11.1415)
    assert (e, n) == (pytest.approx(123.4), pytest.approx(-56.7))

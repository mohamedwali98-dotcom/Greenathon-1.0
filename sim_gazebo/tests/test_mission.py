import math

import numpy as np
import pytest

from fc import mission as M


def test_csv_round_trip(tmp_path):
    wps = [M.Waypoint(0, 0, 5, 0, 1.5), M.Waypoint(10.5, -2, 4.5, 90, 2.0)]
    p = tmp_path / "m.csv"
    M.write_csv(p, wps)
    assert p.read_text().splitlines()[0] == "x,y,z,yaw,speed"
    assert M.read_csv(p) == wps


def test_validate_rejects_altitude_out_of_band():
    with pytest.raises(ValueError, match="altitude"):
        M.validate([M.Waypoint(0, 0, 8, 0, 1)])
    with pytest.raises(ValueError, match="altitude"):
        M.validate([M.Waypoint(0, 0, 2.5, 0, 1)])


def test_validate_rejects_speed_over_limit():
    with pytest.raises(ValueError, match="speed"):
        M.validate([M.Waypoint(0, 0, 5, 0, 2.5)])


def test_footprint_matches_fov():
    w, h = M.footprint(5.0, 65.5, 0.75)
    assert abs(w - 2 * 5 * math.tan(math.radians(65.5 / 2))) < 1e-9
    assert abs(h - 0.75 * w) < 1e-9


def test_lawnmower_spacing_and_coverage():
    wps = M.lawnmower(width=20, length=30, alt=5, speed=1.5, side_overlap=0.6)
    fw, _ = M.footprint(5, 65.5, 0.75)
    spacing = fw * 0.4
    ys = sorted({round(w.y, 6) for w in wps})
    assert np.allclose(np.diff(ys), np.diff(ys)[0])
    assert np.diff(ys)[0] <= spacing + 1e-9
    assert ys[0] - fw / 2 <= 0 + 1e-9 and ys[-1] + fw / 2 >= 20 - 1e-9   # footprints cover the strip
    assert all(w.z == 5 and w.speed == 1.5 for w in wps)
    # boustrophedon: consecutive lanes alternate direction
    assert wps[0].x == 0 and wps[1].x == 30 and wps[2].x == 30 and wps[3].x == 0
    M.validate(wps)


def test_lawnmower_rejects_bad_altitude():
    with pytest.raises(ValueError):
        M.lawnmower(width=20, length=30, alt=10)


def _sampled(traj, n=4000):
    ts = np.linspace(0, traj.duration, n)
    return ts, [traj.sample(t) for t in ts]


def test_trajectory_endpoints_and_limits():
    wps = [M.Waypoint(10, 0, 5, 0, 2.0), M.Waypoint(10, 6, 5, 0, 1.0)]
    traj = M.Trajectory((0, 0, 5), 0.0, wps, a_max=0.6)
    ts, s = _sampled(traj)
    p0, v0, _, _ = s[0]
    p1, v1, _, _ = s[-1]
    assert np.allclose(p0, [0, 0, 5]) and np.allclose(v0, 0)
    assert np.allclose(p1, [10, 6, 5]) and np.allclose(v1, 0, atol=1e-9)
    speeds = np.array([np.linalg.norm(v) for _, v, _, _ in s])
    accs = np.array([np.linalg.norm(a) for _, _, a, _ in s])
    assert speeds.max() <= 2.0 + 1e-9 and accs.max() <= 0.6 + 1e-9
    # second leg is limited to its own waypoint speed
    second = [np.linalg.norm(v) for (p, v, _, _) in s if p[0] > 10 - 1e-9 and p[1] > 0.01]
    assert max(second) <= 1.0 + 1e-9


def test_trajectory_velocity_is_derivative_of_position():
    wps = [M.Waypoint(5, 5, 6, 0, 1.5)]
    traj = M.Trajectory((0, 0, 4), 0.0, wps, a_max=0.5)
    t, h = 3.0, 1e-4
    pa, va, _, _ = traj.sample(t)
    pb, _, _, _ = traj.sample(t + h)
    assert np.allclose((np.array(pb) - pa) / h, va, atol=1e-3)


def test_trajectory_yaw_takes_shortest_way():
    wps = [M.Waypoint(4, 0, 5, -170, 1.0)]
    traj = M.Trajectory((0, 0, 5), math.radians(170), wps, a_max=0.5)
    mid = traj.sample(traj.duration / 2)[3]
    assert abs(abs(math.degrees(mid)) - 180) < 1.0      # passes through 180, not through 0
    end = traj.sample(traj.duration)[3]
    assert abs(math.degrees(end) + 170) < 1e-6


def test_trajectory_segments_and_hold_after_end():
    wps = [M.Waypoint(3, 0, 5, 0, 1.0), M.Waypoint(3, 3, 5, 0, 1.0)]
    traj = M.Trajectory((0, 0, 5), 0.0, wps)
    assert len(traj.segments) == 2
    p, v, a, _ = traj.sample(traj.duration + 10)
    assert np.allclose(p, [3, 3, 5]) and np.allclose(v, 0) and np.allclose(a, 0)

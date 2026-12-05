import numpy as np

from fc.flight import FlightPlan
from fc.mission import Waypoint

WPS = [Waypoint(4, 2, 5, 0, 1.5), Waypoint(10, 2, 5, 0, 1.5), Waypoint(10, 4.5, 5, 0, 1.5)]


def phases(plan, dt=0.05):
    seen, refs, t = [], [], 0.0
    while True:
        r = plan.reference(t)
        if not seen or seen[-1] != r.phase:
            seen.append(r.phase)
        refs.append(r)
        if r.done:
            return seen, refs
        t += dt


def test_phase_order():
    seen, _ = phases(FlightPlan((0, 0, 0.05), WPS, step_x=2.0))
    assert seen == ["takeoff", "hold", "step_x", "transit", "survey", "return", "land", "done"]


def test_no_step_test_when_disabled():
    seen, _ = phases(FlightPlan((0, 0, 0.05), WPS, step_x=0.0))
    assert "step_x" not in seen


def test_reference_continuous_except_step():
    _, refs = phases(FlightPlan((0, 0, 0.05), WPS, step_x=2.0))
    jumps = [(a.phase, b.phase) for a, b in zip(refs, refs[1:]) if np.linalg.norm(b.pos - a.pos) > 0.2]
    assert all(b == "step_x" or a == "step_x" for a, b in jumps)


def test_survey_segments_are_the_csv_legs():
    plan = FlightPlan((0, 0, 0.05), WPS, step_x=0.0)
    assert len(plan.survey_segments) == len(WPS) - 1
    assert np.allclose(plan.survey_segments[0][0], [4, 2, 5])


def test_ends_landed_at_home():
    _, refs = phases(FlightPlan((0, 0, 0.05), WPS))
    assert np.allclose(refs[-1].pos[:2], 0) and refs[-1].pos[2] < 0.1 and refs[-1].done


def test_single_waypoint_rejected():
    import pytest
    with pytest.raises(ValueError, match="2 waypoints"):
        FlightPlan((0, 0, 0.05), WPS[:1])

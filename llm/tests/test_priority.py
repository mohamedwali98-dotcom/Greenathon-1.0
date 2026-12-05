import math
from datetime import datetime
from pathlib import Path

import pytest

from llm.ingest import Detection, load_detections
from llm.priority import compute, load_config, stats_numbers

CFG = {
    "min_confidence": 0.25, "water_scale_m": 20, "default_zone_area_m2": 100,
    "hazard_weights": {"Plastic": 1.0, "Glass": 0.5, "Wood": 0.2},
    "zones": {"A": {"area_m2": 100, "dist_to_water_m": 0}},
}


def det(zone, cls, area, flight="F2", day=5, conf=0.9, dist=None):
    return Detection(flight, datetime(2026, 12, day, 9), 1, zone, cls, conf, 35.0, 11.0, area, dist)


def test_hand_computed_score():
    s = compute([det("A", "Plastic", 0.1), det("A", "Plastic", 0.1)], CFG)
    z = s.zones[0]
    assert z.zone == "A" and z.rank == 1 and z.count == 2
    assert z.by_class["Plastic"].density == pytest.approx(2.0)
    assert z.area_m2 == pytest.approx(0.2)
    assert z.proximity == pytest.approx(2.0)
    assert z.score == pytest.approx(0.8)
    assert z.score_norm == pytest.approx(100.0)
    assert z.change is None and s.previous_flight is None


def test_default_area_and_record_distance():
    s = compute([det("B", "Glass", 0.2, dist=20), det("B", "Glass", 0.4, dist=40)], CFG)
    z = s.zones[0]
    assert z.zone_area_m2 == 100
    assert z.proximity == pytest.approx(1 + math.exp(-30 / 20))  # median distance
    assert z.score == pytest.approx(z.proximity * 0.5 * 2.0 * 0.6)


def test_no_distance_means_proximity_one():
    assert compute([det("B", "Wood", 1.0)], CFG).zones[0].proximity == 1.0


def test_low_confidence_dropped_and_all_low_is_fatal():
    s = compute([det("A", "Plastic", 0.1), det("A", "Plastic", 0.1, conf=0.1)], CFG)
    assert s.zones[0].count == 1
    with pytest.raises(ValueError, match="min_confidence"):
        compute([det("A", "Plastic", 0.1, conf=0.1)], CFG)


def test_change_vs_previous_flight_and_zone_only_in_previous():
    d = [det("A", "Plastic", 0.1, flight="F1", day=4), det("C", "Wood", 0.1, flight="F1", day=4),
         det("A", "Plastic", 0.1), det("A", "Plastic", 0.1), det("A", "Glass", 0.1)]
    s = compute(d, CFG)
    assert (s.current_flight, s.previous_flight) == ("F2", "F1")
    by = {z.zone: z for z in s.zones}
    assert by["A"].change == 2 and by["A"].count == 3
    assert by["C"].count == 0 and by["C"].change == -1 and by["C"].score == 0
    assert [z.zone for z in s.zones] == ["A", "C"]


def test_explicit_flight():
    d = [det("A", "Plastic", 0.1, flight="F1", day=4), det("A", "Plastic", 0.1)]
    s = compute(d, CFG, flight="F1")
    assert s.current_flight == "F1" and s.previous_flight is None


def test_ties_broken_by_zone_id_and_deterministic():
    d = [det("Z9", "Wood", 1.0), det("Z1", "Wood", 1.0), det("Z5", "Wood", 1.0)]
    s1, s2 = compute(d, CFG), compute(list(reversed(d)), CFG)
    assert [z.zone for z in s1.zones] == ["Z1", "Z5", "Z9"]
    assert s1 == s2


def test_totals_and_numbers():
    s = compute([det("A", "Plastic", 0.1), det("A", "Glass", 0.3)], CFG)
    assert s.total_count == 2 and s.total_area_m2 == pytest.approx(0.4)
    assert s.class_totals == {"Glass": 1, "Plastic": 1}
    nums = stats_numbers(s)
    assert 2 in nums and any(abs(n - 0.4) < 1e-9 for n in nums)


def test_fixture_with_repo_config():
    cfg = load_config(Path(__file__).parents[1] / "config.yaml")
    det_ = load_detections(Path(__file__).parent / "data" / "detections.csv").detections
    s = compute(det_, cfg)
    assert s.current_flight == "F2" and s.previous_flight == "F1"
    assert [z.zone for z in s.zones][0] == "Z1"
    assert {z.zone: z.count for z in s.zones} == {"Z1": 4, "Z2": 2, "Z3": 0}

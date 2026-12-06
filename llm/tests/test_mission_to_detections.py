from llm.mission_to_detections import zone_of, to_records

MISSION = {
    "run": "alt5m_x1", "world": {"w": 40.0, "h": 20.0, "classes": ["Glass", "Plastic"]},
    "map": [{"cls": 1, "e": 5.0, "n": -15.0, "score": 0.9, "n_views": 3},    # col 0, shore row
            {"cls": 0, "e": 35.0, "n": -2.0, "score": 0.8, "n_views": 2},    # col 3, inland row
            {"cls": 1, "e": 22.0, "n": -16.0, "score": 0.7, "n_views": 1}],  # no GT nearby
    "gt": [{"id": 1, "cls": 1, "e": 5.2, "n": -15.1, "size_m": 0.5},
           {"id": 2, "cls": 0, "e": 35.0, "n": -2.5, "size_m": 0.2}],
}


def test_zone_of_grid_4x2_shore_is_south_half():
    assert zone_of(5.0, -15.0, 40.0, 20.0) == "S1"
    assert zone_of(35.0, -2.0, 40.0, 20.0) == "D4"
    assert zone_of(40.0, -20.0, 40.0, 20.0) == "S4"  # far corner stays inside the grid


def test_to_records_area_from_nearest_gt_else_class_median():
    recs = to_records(MISSION, start="2026-12-06T09:00:00")
    assert [r["zone"] for r in recs] == ["S1", "D4", "S3"]
    assert [r["class"] for r in recs] == ["Plastic", "Glass", "Plastic"]
    assert recs[0]["area_m2"] == 0.25          # nearest GT within 1.5 m: 0.5 m side -> 0.25 m2
    assert recs[2]["area_m2"] == 0.25          # no GT within 1.5 m: median GT area of its class
    assert recs[0]["flight_id"] == "alt5m_x1" and recs[0]["timestamp"] == "2026-12-06T09:00:00"
    assert 35.2 < recs[0]["lat"] < 35.3 and 11.1 < recs[0]["lon"] < 11.2


def test_zone_config_has_area_and_water_distance():
    from llm.mission_to_detections import zone_config
    z = zone_config(40.0, 20.0)
    assert z["S1"] == {"area_m2": 100.0, "dist_to_water_m": 5.0}
    assert z["D1"] == {"area_m2": 100.0, "dist_to_water_m": 15.0}

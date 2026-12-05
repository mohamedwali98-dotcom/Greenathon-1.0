from pathlib import Path

import pytest

from llm.ingest import CLASSES, load_detections

DATA = Path(__file__).parent / "data"


def test_csv_loads_valid_rows_and_reports_skipped():
    res = load_detections(DATA / "detections.csv")
    assert len(res.detections) == 11
    assert len(res.skipped) == 1
    line, reason = res.skipped[0]
    assert line == 13 and "Spaceship" in reason


def test_json_matches_csv():
    a = load_detections(DATA / "detections.csv").detections
    b = load_detections(DATA / "detections.json").detections
    assert a == b


def test_area_from_pixels_and_gsd():
    det = load_detections(DATA / "detections.csv").detections
    d = [x for x in det if x.flight_id == "F2" and x.frame == 1 and x.confidence == 0.81][0]
    assert d.area_m2 == pytest.approx(4000 * 0.5**2 / 1e4)


def test_cardboar_alias_and_classes():
    det = load_detections(DATA / "detections.csv").detections
    assert "Cardboard" in {d.cls for d in det}
    assert set(CLASSES) == {"Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"}


def test_timestamp_parsed():
    d = load_detections(DATA / "detections.csv").detections[0]
    assert d.timestamp.year == 2026 and d.flight_id == "F1" and d.zone == "Z1"


def test_coco_with_image_gps():
    res = load_detections(DATA / "coco_preds.json", images=DATA / "coco_images.csv")
    det = res.detections
    assert [d.cls for d in det] == ["Plastic", "Glass", "Cardboard"]
    assert det[0].area_m2 == pytest.approx(10000 * 0.25 / 1e4)
    assert det[1].area_m2 == pytest.approx(20 * 50 * 0.25 / 1e4)  # bbox fallback
    assert det[0].zone == "Z1" and det[0].lat == 35.24 and det[0].dist_to_water_m == 12
    assert det[2].dist_to_water_m is None
    assert len(res.skipped) == 1 and "category" in res.skipped[0][1]


def test_coco_needs_images():
    with pytest.raises(ValueError, match="images"):
        load_detections(DATA / "coco_preds.json")


def test_no_valid_rows_is_fatal(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("flight_id,timestamp,frame,zone,class,confidence,lat,lon,area_m2\n"
                 "F1,2026-12-04T09:00:00,1,Z1,Rock,0.9,35,11,0.1\n")
    with pytest.raises(ValueError, match="no valid"):
        load_detections(p)


def test_missing_area_is_skipped(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("flight_id,timestamp,frame,zone,class,confidence,lat,lon,area_m2\n"
                 "F1,2026-12-04T09:00:00,1,Z1,Glass,0.9,35,11,0.1\n"
                 "F1,2026-12-04T09:00:00,1,Z1,Glass,0.9,35,11,\n")
    res = load_detections(p)
    assert len(res.detections) == 1 and "area" in res.skipped[0][1]


def test_sim_fabric_alias(tmp_path):
    p = tmp_path / "sim.csv"
    p.write_text("flight_id,timestamp,frame,zone,class,confidence,lat,lon,area_m2\n"
                 "alt5m_x1,2026-12-05T09:00:00,1,0,Fabric,0.9,35,11,0.1\n")
    assert load_detections(p).detections[0].cls == "Fabrics"

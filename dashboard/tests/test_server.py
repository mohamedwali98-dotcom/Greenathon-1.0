import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from dashboard.infer import Infer, gt_for
from dashboard.server import make_server


def test_gt_bbox_fallback():
    coco = {
        "categories": [{"id": 1, "name": "Cardboar"}],
        "images": [{"id": 7, "file_name": "a.jpg"}],
        "annotations": [{"image_id": 7, "category_id": 1, "segmentation": [], "bbox": [10, 20, 30, 40]}],
    }
    gt = gt_for("a.jpg", coco)
    assert len(gt) == 1 and gt[0]["cls"] == 0 and gt[0]["name"] == "Cardboard"
    assert gt[0]["poly"] == [[10, 20], [40, 20], [40, 60], [10, 60]]


@pytest.fixture(scope="module")
def base():
    srv = make_server(0, Infer())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(url, obj):
    req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health_ready(base):
    t0 = time.time()
    while time.time() - t0 < 60:
        h = json.loads(get(base + "/api/health")[1])
        if h["ready"]:
            assert set(h["models"]) == {"R4_final", "rayen_f1"}
            return
        time.sleep(0.5)
    pytest.fail("not ready")


def test_infer_test_image(base):
    names = json.loads(get(base + "/api/images")[1])
    assert names and names[0]["url"] == "/img/" + names[0]["name"]
    assert get(base + names[0]["url"])[0] == 200
    for m in ("R4_final", "rayen_f1"):
        code, r = post(base + "/api/infer", {"image": names[0]["name"], "model": m})
        assert code == 200
        assert r["ms"] > 0 and r["w"] == r["h"] == 640 and r["model"] == m
        assert all(0 <= d["cls"] < 7 for d in r["dets"])
        assert len(r["gt"]) > 0


def test_traversal_rejected(base):
    assert get(base + "/img/..%2F..%2FREADME.md")[0] == 404
    code, r = post(base + "/api/infer", {"image": "../README.md", "model": "R4_final"})
    assert code == 400 and "error" in r


def test_bad_upload(base):
    code, r = post(base + "/api/infer", {"upload": "data:image/png;base64,AAAA", "model": "R4_final"})
    assert code == 400 and "error" in r


def test_unknown_model(base):
    assert post(base + "/api/infer", {"image": "x.jpg", "model": "nope"})[0] == 400


def test_malformed_requests_get_400(base):
    assert post(base + "/api/infer", ["x"])[0] == 400
    assert post(base + "/api/infer", {"image": ["a"], "model": "R4_final"})[0] == 400
    assert post(base + "/api/infer", {"image": "x.jpg", "model": {"a": 1}})[0] == 400
    assert get(base + "/api/health")[0] == 200  # still serving


def test_bad_content_length_400(base):
    import http.client
    c = http.client.HTTPConnection(base.split("//")[1])
    c.putrequest("POST", "/api/infer")
    c.putheader("Content-Length", "-5")
    c.endheaders()
    assert c.getresponse().status == 400


def test_oversized_body_413(base):
    import http.client
    c = http.client.HTTPConnection(base.split("//")[1])
    c.putrequest("POST", "/api/infer")
    c.putheader("Content-Length", str(16 * 1024 * 1024))
    c.endheaders()
    assert c.getresponse().status == 413
    assert get(base + "/api/health")[0] == 200


def test_model_load_failure_reports_error_and_503():
    srv = make_server(0, Infer({"bad": "does/not/exist.pt"}))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        t0 = time.time()
        while time.time() - t0 < 10:
            h = json.loads(get(url + "/api/health")[1])
            if h.get("error"):
                break
            time.sleep(0.1)
        assert h["ready"] is False and h["error"]
        name = json.loads(get(url + "/api/images")[1])[0]["name"]
        code, r = post(url + "/api/infer", {"image": name, "model": "bad"})
        assert code == 503 and r["error"]
    finally:
        srv.shutdown()


def test_second_server_on_same_port_fails(base):
    port = int(base.rsplit(":", 1)[1])
    with pytest.raises(OSError):
        make_server(port, Infer())


def test_infer_exception_returns_500(base, monkeypatch):
    def boom(self, img, model):
        raise ValueError("boom")
    monkeypatch.setattr(Infer, "run", boom)
    status, body = post(base + "/api/infer", {"model": "R4_final", "image": json.loads(get(base + "/api/images")[1])[0]["name"]})
    assert status == 500 and "boom" in body["error"]

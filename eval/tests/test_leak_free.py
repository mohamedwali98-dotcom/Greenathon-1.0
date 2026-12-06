import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.leak_free import leaky_images, subset  # noqa: E402


def test_leaky_images_uses_inclusive_threshold():
    rows = [{"image": "a.jpg", "min_dhash_to_train": "10"}, {"image": "b.jpg", "min_dhash_to_train": "11"}]
    assert leaky_images(rows, 10) == {"a.jpg"}


def test_subset_drops_images_annotations_and_predictions():
    gt = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
          "annotations": [{"id": 1, "image_id": 1}, {"id": 2, "image_id": 2}], "categories": []}
    dets = [{"image_id": 1}, {"image_id": 2}, {"image_id": 2}]
    g, d = subset(gt, dets, {"a.jpg"})
    assert [i["id"] for i in g["images"]] == [2]
    assert [a["id"] for a in g["annotations"]] == [2]
    assert d == [{"image_id": 2}, {"image_id": 2}]

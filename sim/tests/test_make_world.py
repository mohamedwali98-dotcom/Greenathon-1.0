import json

import cv2
import numpy as np
import pytest

from make_world import build_world, load_world, save_world, write_synthetic_dataset


def _tiny_coco(tmp_path):
    """Three 64x64 tiles; tile 1 holds a red 8x8 square at x=20..28, y=30..38 (class 'Plastic')."""
    imgs = []
    for i in range(3):
        im = np.full((64, 64, 3), 200, np.uint8)
        if i == 1:
            im[30:38, 20:28] = (0, 0, 255)  # BGR red
        cv2.imwrite(str(tmp_path / f"t{i}.png"), im)
        imgs.append({"id": i, "file_name": f"t{i}.png", "width": 64, "height": 64})
    coco = {
        "images": imgs,
        "categories": [{"id": 0, "name": "litter", "supercategory": "none"},
                       {"id": 1, "name": "Glass", "supercategory": "litter"},
                       {"id": 2, "name": "Plastic", "supercategory": "litter"}],
        "annotations": [{"id": 7, "image_id": 1, "category_id": 2, "bbox": [20, 30, 8, 8],
                         "segmentation": [[20, 30, 28, 30, 28, 38, 20, 38]], "area": 64}],
    }
    p = tmp_path / "_annotations.coco.json"
    p.write_text(json.dumps(coco))
    return p


def test_object_position_in_metres_matches_mosaic_tile(tmp_path):
    w = build_world(tmp_path, _tiny_coco(tmp_path), cols=2, world_gsd=0.01)
    assert w.raster.shape == (128, 128, 3)          # 2 cols x 2 rows of 64 px
    assert len(w.objects) == 1
    o = w.objects[0]
    # tile 1 sits at column 1 -> x offset 64 px; centroid (24, 34)
    assert o["e"] == pytest.approx((64 + 24) * 0.01)
    assert o["n"] == pytest.approx(-34 * 0.01)
    assert w.classes[o["cls"]] == "Plastic"
    assert o["size_m"] == pytest.approx(0.08)


def test_super_category_is_not_a_class(tmp_path):
    w = build_world(tmp_path, _tiny_coco(tmp_path), cols=2, world_gsd=0.01)
    assert w.classes == ["Glass", "Plastic"]


def test_raster_pixel_at_object_is_the_object(tmp_path):
    w = build_world(tmp_path, _tiny_coco(tmp_path), cols=2, world_gsd=0.01)
    o = w.objects[0]
    col, row = int(o["e"] / w.gsd), int(-o["n"] / w.gsd)
    assert tuple(w.raster[row, col]) == (0, 0, 255)


def test_max_images_limits_the_mosaic(tmp_path):
    w = build_world(tmp_path, _tiny_coco(tmp_path), cols=1, world_gsd=0.01, max_images=1)
    assert w.raster.shape == (64, 64, 3) and w.objects == []


def test_save_load_round_trip(tmp_path):
    w = build_world(tmp_path, _tiny_coco(tmp_path), cols=2, world_gsd=0.01)
    save_world(w, tmp_path / "world")
    w2 = load_world(tmp_path / "world")
    assert np.array_equal(w2.raster, w.raster)
    assert w2.objects == w.objects and w2.classes == w.classes
    assert (w2.lat0, w2.lon0, w2.gsd) == (w.lat0, w.lon0, w.gsd)


def test_synthetic_dataset_builds(tmp_path):
    img_dir, coco = write_synthetic_dataset(tmp_path / "syn", n_images=4, size=128, seed=0)
    w = build_world(img_dir, coco, cols=2, world_gsd=0.01)
    assert w.raster.shape == (256, 256, 3)
    assert len(w.objects) > 0
    assert w.lat0 == pytest.approx(35.24100) and w.lon0 == pytest.approx(11.14150)

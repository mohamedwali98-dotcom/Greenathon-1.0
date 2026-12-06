import pytest

from quant_loss import load_evaluator, loss_rows


def test_loss_rows_points_vs_fp32():
    rows = loss_rows({"fp32_pt": 0.412, "tflite_fp16": 0.410, "tflite_int8": 0.395}, split="val")
    by = {r["model"]: r for r in rows}
    assert by["fp32_pt"]["loss_pt"] == pytest.approx(0.0)
    assert by["tflite_fp16"]["loss_pt"] == pytest.approx(0.2)  # mAP points = x100
    assert by["tflite_int8"]["loss_pt"] == pytest.approx(1.7)
    assert all(r["split"] == "val" for r in rows)


def test_load_evaluator_missing_module_is_explicit():
    with pytest.raises(ImportError, match="eval/"):
        load_evaluator("eval_does_not_exist_yet.evaluate:evaluate")


def test_load_evaluator_resolves_callable():
    fn = load_evaluator("json:dumps")
    assert fn({"a": 1}) == '{"a": 1}'


def test_remap_ids_maps_ultralytics_stems_to_gt_ids():
    from quant_loss import remap_ids

    gt = {"images": [{"id": 1, "file_name": "a_jpg.jpg"}, {"id": 2, "file_name": "17.jpg"}]}
    preds = [{"image_id": "a_jpg"}, {"image_id": 17}]
    assert [p["image_id"] for p in remap_ids(preds, gt)] == [1, 2]

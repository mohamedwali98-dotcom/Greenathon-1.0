import json
from pathlib import Path

import numpy as np
import pytest

from eval.bootstrap_ci import coco_eval_images, map_from, paired_bootstrap

REPO = Path(__file__).resolve().parents[2]
GT = REPO / "results" / "p4" / "gt_test.json"
PRED = REPO / "results" / "p4" / "pred_test.json"


@pytest.mark.skipif(not PRED.exists(), reason="needs the P4 test predictions")
def test_full_sample_matches_pycocotools():
    per_img, n = coco_eval_images(GT, PRED)
    ours = map_from(per_img, np.arange(n))
    ref = json.loads((REPO / "results" / "p4" / "metrics_test.json").read_text())["segm_mAP50_95"]
    assert ours == pytest.approx(ref, abs=1e-9)


def test_identical_models_give_zero_difference():
    # two images, one category, one perfect detection each
    one = [{"scores": np.array([0.9]), "tp": np.ones((10, 1), bool), "ign": np.zeros((10, 1), bool), "npig": 1}]
    per_img = {1: one + one}
    out = paired_bootstrap({1: [one[0], one[0]]}, {1: [one[0], one[0]]}, 2, b=50, seed=0)
    assert out["diff"]["mean"] == 0 and out["diff"]["p"] == 1.0
    assert map_from(per_img, np.arange(2)) == pytest.approx(1.0)

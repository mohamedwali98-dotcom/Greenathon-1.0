# Phase 2 — Family 2 (YOLO26-seg NMS-Free) vs. Family 1 (YOLO11-seg)

## 1. Overall Leaderboard (VALID vs. Unseen TEST)

| Family / Run | Model | Head Mode | Params | Val Mask mAP50-95 | Test Mask mAP50 | **Test Mask mAP50-95** | Test Box mAP50-95 | Test Mask F1 | Infer+Post (ms) | FPS | Train (min) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| F1: F1_baseline_s42 | yolo11n-seg.pt | Anchor-Free + NMS | 2.86M | 0.5248 | 0.7290 | **0.4908** | 0.5654 | 0.7176 | 7.95 | 125.8 | 48.2 |
| F2: F2_nano_fast_s42 (e2e) | yolo26n-seg.pt | NMS-Free (one-to-one) | 3.09M | 0.5160 | 0.7172 | **0.4776** | 0.5522 | 0.7024 | 6.16 | 135.3 | 73.7 |
| F2: F2_nano_fast_s42 (o2m) | yolo26n-seg.pt | Standard (one-to-many+NMS) | 3.09M | 0.5316 | 0.7286 | **0.4872** | 0.5544 | 0.7181 | 6.35 | 132.6 | 73.7 |

## 2. Per-Class Unseen TEST Mask mAP@50-95 (All 7 Classes)

| Run | Cardboar | Fabrics | Glass | Metal | Other | Plastic | Wood |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| F1: F1_baseline_s42 | 0.4506 | 0.3908 | 0.6395 | 0.7293 | 0.2074 | 0.5437 | 0.4741 |
| F2: F2_nano_fast_s42 (e2e) | 0.4288 | 0.3444 | 0.6260 | 0.6922 | 0.1889 | 0.5619 | 0.5012 |
| F2: F2_nano_fast_s42 (o2m) | 0.4385 | 0.3691 | 0.6309 | 0.7087 | 0.1996 | 0.5618 | 0.5018 |

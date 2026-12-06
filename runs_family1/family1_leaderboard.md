# Phase 2 — Family 1 (YOLO11-seg) Benchmark Leaderboard

## 1. Per-Run Results (VALID vs. Unseen TEST)

| Run | Model | Params | Val Mask mAP50-95 | Test Mask mAP50 | **Test Mask mAP50-95** | Test Box mAP50-95 | Test Mask F1 | Weakest Class | FPS | Train (min) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| F1_baseline_s42 | yolo11n-seg.pt | 2.86M | 0.5248 | 0.7290 | **0.4908** | 0.5654 | 0.7176 | Other (0.207) | 125.8 | 48.2 |

## 2. Per-Class Unseen TEST Mask mAP@50-95 (All 7 Classes)

| Run | Cardboar | Fabrics | Glass | Metal | Other | Plastic | Wood |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| F1_baseline_s42 | 0.4506 | 0.3908 | 0.6395 | 0.7293 | 0.2074 | 0.5437 | 0.4741 |

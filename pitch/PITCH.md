# 5-minute pitch + live demo (13:00)

Lead: Wali. 8 slides, ~35 s each, demo inside slide 6. Every number below is in the repo (file in brackets).

| # | Slide | Say (one line) | Show |
|---|---|---|---|
| 1 | Problem | Litter on Tunisian beaches is surveyed by hand; drones see it, but nadir images are small, rotated and long-tailed. | drone test image with masks (`figures/boards_demo_frame.png`, one corner) |
| 2 | Data | Plastic is half of all objects; we balanced the classes and proved the test set is not leaked (1 of 262 near-duplicates). | `figures/p1_class_balance.png`, `figures/p1_leakage.png` |
| 3 | Foundation-model teacher | SAM 2.1 checks every label (median IoU 0.93) and cuts 2,100 clean objects that we paste into 1,472 new beach images. | `figures/p3_sam_audit.png`, `figures/p3_copypaste_examples.png` |
| 4 | Proof | Same budget for every row, gate fixed before test: high-res masks rejected, copy-paste kept at seed 0 (+0.77 val), but 3 seeds put it inside the noise (p = 0.79) and a matched 50-epoch control shows the gain is longer training: we say so. Final 52.77 test (jury metric). | `figures/p3_ablation.png`, `tables/p3_ablation_full.csv` |
| 5 | Agent | An agent ran every experiment overnight, logged each parameter and rebuilt the tables and Pareto plot by itself. | `figures/agent_workflow_diagram.png`, `figures/agent_pareto.png` |
| 6 | On the board — **live demo** | The final 2.9 M-parameter model runs on our phone's GPU; split screen: the same model on 4 boards, one per jury category. | phone live + `sim/out/board_demo.mp4`, `figures/boards_comparison.png` |
| 7 | The mission | Our drone, from CAD and CFD to a Gazebo survey at 3–7 m; a local LLM turns detections into a cleaning-priority report. | `figures/gazebo_path.png`, `figures/sim_litter_map.png`, `figures/llm_priority_by_zone.png` |
| 8 | Impact + ask | One flight maps a beach in minutes; next: real flights with the municipality. | results card: final mAP 52.77, mIoU 63.28, phone FPS/W (TBD) |

## Demo script (60 s, slide 6)

1. Phone already running the TFLite model on a test image folder (screen mirrored). Say the FPS shown.
2. Switch to `board_demo.mp4`: point at the ESP32 corner lagging 5.6 s and showing boxes only, and the phone corner keeping up.
3. Backup if the phone fails: the same video alone.

## Q&A cheat sheet

- Why YOLO11n, not YOLO26n? Same data: YOLO26 is ~23 % faster but 0.4–1.3 points lower on test (`results/multiarch.csv`).
- Does the foundation model really help? Not measurably: seed 0 showed +0.77 val, but over 3 seeds R2 = 55.47 ± 1.21 vs R0 = 55.21 ± 1.02 (Welch p = 0.79); its real use is the SAM label audit (median IoU 0.93) — `report/REPORT.md` §4, `results/seeds_test.csv`.
- Why not R3? It re-adds high-res masks, which lowered val by 0.94; we never select on test.
- Seeds? 3 seeds each for R0, R2, R3 at 25 epochs (`results/seeds_test.csv`); the 50-epoch seed runs did not finish.
- Leakage? dHash audit, G1 = G2 within 0.01 (`tables/p3_generalization.csv`).

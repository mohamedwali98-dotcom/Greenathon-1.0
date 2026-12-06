# Coastal-FoundationSeg — foundation-model teachers for a phone-deployable litter segmenter

GREENATHON 1.0 · Challenge 1 · Team: Rayen (data & foundation models), Ayoub (training & evaluation), Wali (embedded, agent, simulation)

> Draft, 6 Dec 2026 05:30, final model frozen. Lines marked **TBD** are filled in at the 06:45 model freeze and after the phone benchmark. Every number comes from a file in the repo; the file is named next to it.

## 1. Problem and why drone images are hard (originality)

Drone images of Tunisian Mediterranean beaches (TUN-MED-MAR-UAV-LITTER, 7 classes: Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood). They differ from everyday photos in four ways, and each of our choices answers one of them:

| Drone-image problem | Evidence in our data | What we do |
|---|---|---|
| Top-down view: no "up", objects at any angle | nadir frames | rotation/flip augmentation in copy-paste (0–360°) |
| Small objects, a few hundred pixels | median object area, `figures/p1_class_balance.png` | 640 input kept (the jury's size), copy-paste at 0.85–1.15 scale |
| Long tail: Plastic is ~49 % of train instances (10,319 of 20,986) | `results/p1_class_stats.csv` | mandatory balancing + SAM 2.1 copy-paste of rare classes |
| Look-alike backgrounds (Posidonia, sand, rock, shells) | weakest class "Other" (22.5 test AP) | context-aware pasting, background kept realistic |

State of the art (short): YOLO11-seg is the best published model on this dataset (organizers' benchmark); copy-paste gives large gains on rare classes (Ghiasi 2021, +3.6 mask AP on LVIS rare); SAM 2 masks are a strong but imperfect annotator against polygon ground truth (Kirillov 2023; Ravi 2024).

## 2. Data (P1)

- Source: Roboflow v1 release linked in the spec; balanced set prepared by Rayen (`data/balanced_dataset/dataset_yolo_seg_5D`, report in `plots and reports/`).
- Balancing before/after: `figures/p1_class_balance.png`, `figures/p1_imbalance_dashboard.png`.
- Test never seen in training: train/val/test leakage audit `figures/p1_leakage.png`; our own dHash audit (`results/p1_leak_check.csv`) finds 1 of 262 test images within Hamming ≤ 10 of a train image. G2 = the other 261 images.
- Mask quality: visual grid `figures/p1_mask_qc_grid.jpg`; SAM 2.1 box-prompt vs polygon IoU over 2,155 train instances, median 0.927 (`results/fm_sam_iou.csv`, `figures/p3_sam_audit.png`).

<img src="../figures/p1_class_balance.png" style="width:78%"><p align="center"><i>Figure 1 — class balance before/after (instances and pixels).</i></p>


## 3. Baseline (P2)

YOLO11n-seg, COCO-pretrained, all Ultralytics defaults, 640×640, 25 epochs, batch 16, seed 0, RTX 3050 6 GB (`params_versions/`).
Why: best published family on this dataset, 2.9 M parameters / 9.8 GFLOPs, so it runs on a phone GPU at 640; 25 epochs is the largest budget that let every ablation row finish overnight on one GPU, identical for all rows.

| | val mask mAP50-95 | test mask mAP50-95 | test mask mAP50 | test mIoU |
|---|---|---|---|---|
| R0 baseline (seed 0) | 55.69 | 52.02 | 73.74 | 59.74 |

Per class (test mask AP50-95): Cardboard 50.4 · Fabrics 36.8 · Glass 67.2 · Metal 76.8 · Other 22.5 · Plastic 56.9 · Wood 53.6 (`tables/p3_per_class.csv`).

## 4. Foundation-model contributions (P3)

**C1 — SAM 2.1 audit and pseudo-annotation.** For each train instance, SAM 2.1 (box prompt) segments the object; instances whose SAM mask agrees with the polygon (IoU ≥ 0.7) form a clean bank of 300 per class (`results/fm_copypaste_stats.csv`).

**C2 — SAM 2.1 copy-paste of rare classes.** 1,472 synthetic train images: bank instances pasted onto other beach images with random rotation and scale, balancing the classes (Cardboard 430, Glass 405, Metal 400, Other 396, Fabrics 389, Plastic 388, Wood 355 pasted instances). Zero inference cost. Examples: `figures/p3_copypaste_examples.png`.

<img src="../figures/p3_copypaste_examples.png" style="width:70%"><p align="center"><i>Figure 2 — SAM 2.1 copy-paste examples.</i></p>


**Training-side change (control row).** R1 = high-resolution mask supervision (`mask_ratio 2`, no overlap merging).

### Ablation (seed 0, identical budget; `tables/p3_ablation_full.csv`, `figures/p3_ablation.png`)

| Row | = previous + | val mAP50-95 | test mAP50-95 | Δ test vs R0 | test mIoU |
|---|---|---|---|---|---|
| R0 | baseline | 55.69 | 52.02 | — | 59.74 |
| R1 | high-res masks | 54.76 | 51.62 | −0.41 | 61.08 |
| R2 | SAM 2.1 copy-paste | **56.46** | 51.88 | −0.14 | **63.65** |
| R3 | R1 + R2 | 55.88 | 51.07 | −0.95 | 60.23 |
| R4 | R2 trained 25 more epochs (50 total) | **57.57** | **52.70** | +0.68 | 63.28 |
| R0-long | R0 trained 50 epochs (control) | 57.39 | 52.49 | +0.47 | 63.38 |

Gate rule fixed before seeing test: keep a component only if it raises **val** mask mAP50-95. R1 lowers val by 0.94 → dropped (it does raise mAP50 by +1.5 and mIoU by +1.3: sharper masks, but not at high IoU). R2 raises val by +0.77 → kept. The 25-epoch curves were still rising, so R2 was trained 25 more epochs from its last checkpoint (AdamW, lr0 5e-4): R4 raises val by another +1.11. **Final model = R4_fmcp_long** (frozen 07:20, `deploy/models/final/best.pt` + `best.onnx`); R0-long (baseline at 50 epochs) is the matched control.

**Honest reading.** At the 50-epoch budget the copy-paste model is only +0.18 above the matched control on val and +0.21 on test (Ultralytics); with pycocotools the control is 0.33 *higher* (53.10 vs 52.77). Most of the gain over R0 comes from training longer; the copy-paste contribution is clear at 25 epochs (+0.77 val, +3.9 mIoU) and within seed noise at 50. The seeds of R4 and R0-long (below) decide whether it is significant. We keep R4 as final because the selection rule is val, fixed in advance; we never select on test. R3 (R1 + R2) is reported for the ablation only: it re-adds a component that failed the gate, and indeed scores below R2 on val (55.88 vs 56.46) and test (51.07): high-res mask supervision hurts even with copy-paste.
With the jury's evaluator (pycocotools, `tables/p3_generalization.csv`) the final model scores **52.77** on test, +1.45 over R0 (51.32); at equal 25 epochs copy-paste alone gives +0.51 and test mIoU **+3.9** (63.65 vs 59.74) at seed 0, but over 3 seeds this is within noise (see Seeds).

<img src="../figures/p3_ablation.png" style="width:70%"><p align="center"><i>Figure 3 — ablation, test mask mAP50-95 and mIoU per row.</i></p>


### Seeds (mean ± std, 95 % CI, Welch t-test; `results/seeds_test.csv`)

Same 25-epoch budget, seeds 0–2 (Ayoub, Rayen and the laptop). 95 % CI = mean ± t(0.975, 2)·std/√3.

| Row | n | Val mask mAP50-95 | Test mask mAP50-95 | Test mAP (pycocotools) | Test mIoU |
|---|---|---|---|---|---|
| R0 baseline | 3 | 55.21 ± 1.02 (CI ± 2.53) | 51.68 ± 0.47 (± 1.17) | 51.07 ± 0.49 | 61.38 ± 1.42 |
| R2 SAM copy-paste | 3 | 55.47 ± 1.21 (CI ± 3.00) | 50.89 ± 0.90 (± 2.24) | 50.76 ± 1.18 | 60.84 ± 2.97 |
| R3 DINOv2 + copy-paste | 3 | 50.40 ± 0.82 | 47.88 ± 1.00 | 46.63 ± 1.03 | 59.17 ± 1.41 |

Welch t-test R2 vs R0: val p = 0.79, test p = 0.27, mIoU p = 0.80. **Honest reading:** with 3 seeds the copy-paste gain seen at seed 0 (+0.77 val, +3.9 mIoU) is inside seed-to-seed noise; the data does not show that it helps or hurts. The seed runs of R4 and R0-long (50 epochs) stopped at 08:40 without writing a result, so those two rows stay at n = 1. R3-DINOv2 is clearly lower (−4.8 val). Source: `results/seeds_test.csv`.

### Generalization (never-seen images)

| Set | What | R0 | Final |
|---|---|---|---|
| G1 | official test (262 images), pycocotools | 51.32 | **52.77** |
| G2 | G1 minus near-duplicates of train/val (261) | 51.31 | **52.77** |

Matched 50-epoch control R0-long: G1 53.10, G2 53.09.

G1 ≈ G2: the one near-duplicate image does not inflate the score.

## 5. Test score (P4)

Submission `TeamName_predictions.json` (COCO RLE, checked with pycocotools: all image and category ids match the test GT). Final (R4): mask mAP50-95 **52.77** (pycocotools) / 52.70 (Ultralytics), mIoU **63.28**. File: `results/p4_final/TeamName_predictions.json` (rename to `<NomEquipe>_predictions.json` at upload).

## 6. Multi-architecture comparison (bonus)

Same data, seed 42, Rayen's runs (`runs_family1/`, `train/runs_family2/`):

| Model | Params | val mask mAP50-95 | test mask mAP50-95 | infer+post (ms, GPU) |
|---|---|---|---|---|
| YOLO11n-seg | 2.86 M | 52.48 | 49.08 | 7.95 |
| YOLO26n-seg, NMS-free head | 3.09 M | 51.60 | 47.76 | 6.16 |
| YOLO26n-seg, one-to-many + NMS | 3.09 M | 53.16 | 48.72 | 6.35 |

YOLO26 is ~23 % faster end-to-end but 0.4–1.3 points lower on test → YOLO11n-seg kept as the student.

## 7. Embedded deployment (P5) — Redmi Note 14 Pro+ (smartphone category)

Export: `.pt` → ONNX (deliverable) and TFLite FP16 / INT8 (phone GPU / CPU), `deploy/export_phone.py`. Benchmark `deploy/phone_bench.py` (TFLite `benchmark_model`, 30 warm-up + 1,024 timed runs at 640×640), power with an inline USB-C meter (`deploy/phone_power.py`).
FPS, latency p50/p95, RAM, size, W, J/image, FPS/W, temperature, FP16/INT8 accuracy loss: **TBD (phone session)**. Complexity of the final model: 2.86 M params, 9.9 GFLOPs at 640 (9.7 fused) (MACs ≈ GFLOPs / 2).

Board simulator (`sim/board_sim.py`, `figures/boards_comparison.png`, `figures/boards_demo_frame.png`): the final model replayed at the speed of one board per jury category (Jetson Orin Nano, our phone, Pi 5, ESP32-S3) in a 4-corner split screen; speeds are labelled estimated until measured.

<img src="../figures/boards_comparison.png" style="width:85%"><p align="center"><i>Figure 4 — board comparison (FPS with jury level, energy per image).</i></p>


## 8. AI agent (P6)

The agent (`agent/agent.py`, n8n workflow `agent/n8n_workflow.json`, canvas `figures/agent_n8n_canvas.png`) reads `agent/queue.yaml`, launches each run with `train/run_exp.py`, logs parameters, versions and git hash per run (`agent/logs/agent_log.jsonl`), rebuilds the ablation table (`agent/make_ablation.py`) and the accuracy–latency–energy Pareto plot (`agent/pareto.py`, `figures/agent_pareto.png`). It ran the whole overnight ablation unattended.

<img src="../figures/agent_workflow_diagram.png" style="width:70%"><p align="center"><i>Figure 5 — agent workflow.</i></p>


## 9. Simulated UAV mission (bonus)

Gazebo model of our drone (airframe from our CAD and CFD drag) flies a lawnmower survey at 3–7 m with a nadir camera over Ayoub's Rejiche Beach world (Blender scene exported to Gazebo: terrain, sea, 240 litter pieces, stones, posidonia; `sim_gazebo/models/rejiche_beach`), cascaded PID with feed-forward and anti-windup, wind gusts (`sim_gazebo/`, `figures/gazebo_*`). The survey frames feed the litter map and the local LLM report (qwen3:4b + RAG; every number checked against computed statistics: `llm/`, `results/llm_report.md`).

<img src="../figures/gazebo_path.png" style="width:55%"><p align="center"><i>Figure 6 — simulated survey path in Gazebo.</i></p>


## 10. Reproducibility (P7)

`params_versions/` (pinned versions, environment, shared budget), `params_versions/REPRODUCE.md`, one JSON per run in `results/` (config, seed, versions, git hash, GPU, wall time, metrics).

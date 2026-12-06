# Greenathon 1.0 — Coastal-FoundationSeg

Segmenting coastal litter in drone images with a light segmentation model trained from foundation models, and running it on an embedded board.

**GREENATHON 1.0** · 5–6 December 2026 · ENSIT, Tunis
**Team:** Wali · Rayen · Ayoub

---

## Challenge

Use foundation models (SAM 2, DINOv2, and open-vocabulary detectors such as Grounding DINO or OWL-ViT) as **teachers** to train a light, accurate **student** segmentation model that is small enough for an embedded board.

- **Dataset:** [TUN-MED-MAR-UAV-LITTER](https://universe.roboflow.com/anas-aouadi28tuc/tunisian-mediterranean-coastal-marine-litter-trash-dataset-drone-based-real-world-images/dataset/1) (Roboflow), drone images of litter on Tunisian coasts.
- **Student model:** chosen from one of the 8 proposed families:

  | # | Family | # | Family |
  |---|---|---|---|
  | 1 | YOLO11 n/s | 5 | RT-DETRv2 |
  | 2 | YOLO26 n/s | 6 | D-FINE |
  | 3 | YOLOv12 n/s | 7 | DEIM (training strategy for RT-DETR / D-FINE) |
  | 4 | YOLOv13 n/s | 8 | RF-DETR Nano/Small |

- **Expected method:** baseline → contribution → ablation → 3–5 seeds → test on never-seen images → embedded → statistical analysis.

### Rules to keep in mind

- **Class balancing is mandatory.** Work only on the balanced dataset.
- **Test images are never used** for training or validation.
- External public data (for example BePLi Dataset v2) is allowed if it is declared in the report.
- Foundation models are teachers only. **Masks must come from the final model.** Families 5–7 need a segmentation head to be added.
- Embedded measurements use a **640 × 640** input, on our own board, with a jury member present.

---

## Scoring (100 points + 15 bonus)

| Part | Points |
|---|---|
| P1 — Data preparation (balancing, unseen test set, mask quality check) | 5 |
| P2 — Baseline (one of the 8 families, no foundation model) | 5 |
| P3 — Foundation-model contribution (method, mAP gain, generalisation, ablation, seeds, originality) | 30 |
| P4 — Test-set results (mask mAP50-95 ranking, mIoU) | 10 |
| P5 — Embedded deployment and energy | 30 |
| P6 — AI agents / AutoML (optional, e.g. n8n) | 10 |
| P7 — Report (≤ 10 pages) and 5-min pitch with demo | 10 |
| Bonus — Multi-architecture comparison | +5 |
| Bonus — Simulated UAV mission | +10 |

Tie-break: best test mask mAP, then best FPS level.

### Embedded scoring by board category

| Board category | FPS (levels 1 · 2 · 3 · 4) | p95 latency, ms (4 · 2 · 1 pts) |
|---|---|---|
| Embedded GPU (Jetson…) | ≥ 30 · 15–30 · 5–15 · < 5 | < 40 · 40–100 · > 100 |
| Single-board computer (Raspberry Pi…) or smartphone | ≥ 10 · 5–10 · 2–5 · < 2 | < 150 · 150–500 · > 500 |
| Microcontroller (STM32…) | ≥ 5 · 2–5 · 0.5–2 · < 0.5 | < 300 · 300–1000 · > 1000 |

---

## Submission

- Test-set predictions in **COCO JSON with masks**, one file per team: `NomEquipe_predictions.json`, uploaded to the team's shared Google Drive folder.
- **At most 5 submissions.** Only the last one counts.
- One compressed folder with:
  - [ ] Model (`.pt` and `.onnx`)
  - [ ] Code, parameters file, versions
  - [ ] PDF report (≤ 10 pages), stating the exact board model, memory and model format
  - [ ] AI-agent workflow diagram
  - [ ] Test-set results of the 3–5 seeds
  - [ ] Accuracy–latency–energy curve

---

## Schedule

| When | What |
|---|---|
| 5 Dec, 13:00 | Challenge starts |
| 6 Dec, 09:00–12:00 | Board measurements (15-min slot per team) |
| 6 Dec, 12:00–13:00 | End of challenge, deliverables upload |
| 6 Dec, 13:00–16:00 | Team pitches |
| 6 Dec, 16:00 | Results and prizes |

---

## Repository structure

```
WINNING_PLAN.md          main plan (start here)
README.md
data/      Rayen  — stats, leakage audit, balancing
└── balanced_dataset/   the balanced 5D dataset (COCO + YOLO-seg) + its QA plots
fm/        Rayen  — SAM 2 / DINOv2 / OWLv2 teacher methods (weights/ = sam2.1_t.pt)
train/     Ayoub  — run_exp.py, configs, Kaggle template
├── train_family1_yolo11_seg.py · train_family2_yolo26_seg.py
├── weights/        pretrained yolo11n-seg.pt
├── runs/ · runs_family1/ · runs_family2/   training / val outputs
eval/      Ayoub  — pycocotools eval, mIoU, stats, submission JSON
agent/     Wali   — n8n agent, ablation builder, Pareto (P6)
deploy/    Wali   — phone export, benchmark, power/thermal (P5)
sim/       Wali   — simulated drone mission (bonus +10)
└── webapp_3d/      3D web viewer of the mission
llm/       Wali   — local qwen3:4b litter report, RAG + vector DB
sim_gazebo/ Wali  — Gazebo PID flight sim of our drone
results/   all    — one JSON per run + CSVs (source of every number)
tables/    all    — P3 ablation / per-class tables
params_versions/ all — pinned versions, params.yaml, REPRODUCE.md (P7)
figures/   all    — report and pitch figures
report/    Rayen  — report source + final PDF (≤ 10 pages)
pitch/     Wali   — deck, demo video, results card
Cad/       Wali   — airframe CAD, CFD, drop test, Blender beach map
└── blender_rejiche_beach/  Blender model of the Rejiche beach
docs/
├── Challenge_1_…_GREENATHON_1.0.pdf   challenge spec
├── HARDWARE_SELECTION.md              why the phone is the jury board
├── REPORT_CRITERIA.md                 report rules, 10-page budget, checklist
├── tasks/        M1_RAYEN.md · M2_AYOUB.md · M3_WALI.md
├── plans/        GREENATHON_MASTER_PLAN.md (CoFoSeg-Guard)
├── analysis/     judge audit, math audit, data shortcomings
├── cofoseg_plan/ experiment matrix, GCPs, pitch script, report template
└── superpowers/  phone embedded plan, ESP32-S3 design (superseded)
```

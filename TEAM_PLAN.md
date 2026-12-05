# GREENATHON 1.0 — Coastal-FoundationSeg · Team Plan

**Team:** Wali · Rayen · Ayoub
**Challenge:** Segment coastal litter in drone images (TUN-MED-MAR-UAV-LITTER, Roboflow) by using foundation models (SAM 2, DINOv2, Grounding DINO / OWL-ViT) to train a **light segmentation model that runs on an embedded board**.
**Dates:** 5 Dec 13:00 → 6 Dec 13:00 (ENSIT, Tunis) · **≈ 23 hours total**

---

## 0. Hard deadlines (from the spec)

| When | What |
|---|---|
| **5 Dec 13:00** | Challenge starts |
| **6 Dec 09:00–12:00** | **Board measurement slot (15 min, with jury)** → model must be frozen and exported **before 08:30** |
| **6 Dec 12:00–13:00** | End + upload all deliverables |
| **6 Dec 13:00–16:00** | 5-min pitch with demo |
| Anytime | Max **5 submissions** of `NomEquipe_predictions.json` (COCO JSON, masks required). The last one counts |

---

## 1. Where the points are (100 + 15 bonus)

| Part | Points | Owner |
|---|---|---|
| P1 Data preparation (balancing is **mandatory**) | 5 | Rayen |
| P2 Baseline (one of the 8 families, no foundation model) | 5 | Rayen |
| **P3 Foundation-model contribution** | **30** | Rayen (lead) + All |
| P4 Test results (mask mAP50-95 ranking + mIoU) | 10 | Rayen |
| **P5 Embedded + energy** | **30** | Ayoub (lead) + Wali |
| P6 AI agent / AutoML (optional, e.g. n8n) | 10 | Ayoub |
| P7 Report + pitch | 10 | All |
| Bonus: multi-architecture comparison | +5 | Rayen |
| **Bonus: UAV simulated mission** | **+10** | Wali |

```
           ┌─────────── Rayen: P1 → P2 → P3 → P4 (+5 bonus) ───────────┐
 Dataset → │ balance → baseline YOLO-seg → SAM2/DINOv2 boost → test JSON │ → best.pt
           └────────────────────────────────────────────────────────────┘
                                         │
             ┌───────────────────────────┴───────────────────────────┐
             ▼                                                       ▼
 Ayoub: P5 export + board + energy, P6 n8n agent       Wali: +10 Gazebo UAV mission,
        dashboard for the pitch                               board choice + power setup
             └───────────────────── All: P7 report + pitch ──────────┘
```

---

## 2. Technical choices (decide in the first hour)

| Decision | Recommendation | Why |
|---|---|---|
| Baseline (P2) | **YOLO11n-seg** (family 1) | Has a segmentation head built in, trains fast, it's the reference |
| Final "student" model | **YOLO26n-seg or YOLO11s-seg** | Families 5–7 (DETR) need us to add a mask head and are heavy, so they're risky for the 30 embedded points |
| Teacher (P3) | **SAM 2** box-prompted masks (+ Grounding DINO for missed objects) | Turns boxes into precise masks; if the dataset only has boxes, this step is required anyway |
| Drone-specific idea (originality, 5 pts) | **Small objects:** P2 head / tiling (SAHI-style) / higher input size during training | Litter is tiny in drone images, and the jury asks for a justification based on drone images |
| Board | **Jetson (Orin Nano/NX) if we have one**, else Raspberry Pi 5 | Jetson level 1 = ≥ 30 FPS and p95 < 40 ms; Pi level 1 = ≥ 10 FPS, which is hard for seg at 640×640 |
| Export | TensorRT FP16 (Jetson) / NCNN or ONNX INT8 (Pi) | Must also report mAP loss after quantization (2 pts) |
| Training compute | Our laptops' GPUs + Kaggle/Colab in parallel | Needed to run 3–5 seeds on time |

> **Check first:** does the Roboflow export contain **polygons or only boxes**? If boxes only → SAM 2 pseudo-masks become step 1 of P3.

---

## 3. Tasks per member

### Rayen — AI model (P1, P2, P3, P4, +5 bonus)

| # | Task | Points | Done when |
|---|---|---|---|
| R1 | Download the dataset, compute class stats, check for leaks between splits | P1 | Class histogram "before" saved |
| R2 | **Balance** the classes (oversample / augment rare classes / class weights) and freeze a **test set never used in train/val** | P1 (4) | Histogram "after" + test split frozen |
| R3 | Visually check mask quality (grid of 20 images) | P1 (1) | `figures/mask_check.png` |
| R4 | Train **YOLO11n-seg baseline**, no foundation model, with justified hyperparameters | P2 (5) | Val mask mAP logged |
| R5 | **P3 contribution:** SAM 2 pseudo-masks → retrain; then add the small-object trick | P3 (6+6) | Gain in mask mAP vs baseline (+5 or more = 6 pts) |
| R6 | **Ablation table:** baseline / +balancing / +SAM2 masks / +small-object trick (+ distillation if time) | P3 (5) | Table with the gain of each step |
| R7 | **3–5 seeds** of the final model → mean ± std | P3 (4) | Table in the report |
| R8 | Test-set evaluation (generalisation) + `NomEquipe_predictions.json` | P3 (4) + P4 (10) | 1st submission by **6 Dec 02:00**, final by 11:30 |
| R9 | Train a 2nd family (e.g. RF-DETR Nano or YOLOv12n-seg) under the same conditions | +5 bonus | Comparison table |
| R10 | Related-work paragraph (SAM 2, DINOv2, small objects in UAV images) | P3 originality | Text in the report |

**Swarm / A\***: not scored directly. Reuse them **only** in the bonus simulation (coverage path for the survey drone), given to Wali as a waypoint list.

### Wali — Simulation, hardware selection, measurement (+10 bonus, P5 support)

| # | Task | Points | Done when |
|---|---|---|---|
| W1 | **Choose the board** (exact model, RAM) and plan the measurement setup: **USB wattmeter**, temperature reading (`tegrastats` / `vcgencmd`), fan/heatsink | P5 | Board ready on 5 Dec evening |
| W2 | Gazebo world (ROS 2 Jazzy + Gazebo Harmonic): beach + sea + litter models scattered on the sand | +10 | World loads |
| W3 | Drone in the sim: our QuadPlane SDF **or** PX4 `x500` with a downward camera (use whichever flies first, don't lose time) | +10 | Drone flies a survey |
| W4 | Survey mission: lawnmower path at a realistic altitude/speed (compute the image resolution on the ground, in cm/pixel) | +10 | Mission script |
| W5 | ROS 2 node: camera image → our exported model → masks → litter positions on a map | +10 | Video of the mission with live masks |
| W6 | Short "real experiment" section: altitude, ground resolution, coverage, how to deploy on our VTOL | +10 | 1 page in the report + 1 pitch slide |
| W7 | Help Ayoub measure on the board (thermal throttling, power) | P5 | Numbers in the table |

> CFD/stress simulations of the airframe **earn no points** here. At most one slide showing the VTOL that would carry the board.

### Ayoub — Embedded deployment, AI agent, UI (P5, P6)

| # | Task | Points | Done when |
|---|---|---|---|
| A1 | Set up the board (OS, JetPack/Python, ONNX Runtime / TensorRT / NCNN) **on day 1** | P5 | `hello world` inference works |
| A2 | Export the model: `.pt` → `.onnx` → TensorRT / NCNN (FP16 and INT8) | P5 (3) | Files exported |
| A3 | Benchmark script at **640×640**: FPS, latency **p50 / p95**, RAM, model size (MB) | P5 (3+6+4+3) | `bench.csv` |
| A4 | Energy: power (W), **J/image**, **FPS/W** with the USB wattmeter; temperature + throttling | P5 (5+2) | Numbers in a table |
| A5 | mAP before vs after quantization; MACs/FLOPs + number of parameters | P5 (2+2) | Table |
| A6 | **n8n agent (P6):** launches experiments (hyperparams/seeds), logs params, computes metrics, builds ablation | P6 (4+3) | Workflow + logs |
| A7 | Automatic **Pareto curve** accuracy–latency–energy + workflow diagram | P6 (3) | `figures/pareto.png` |
| A8 | Small live demo UI (camera/video → masks + FPS/power on screen) for the pitch | P7 demo | Runs on the board |
| A9 | Rehearse the 15-min jury measurement with a checklist | P5 | Dry run done before 08:30 |

### All of us — AI responsibilities (P7 + rigor)

| Responsibility | Detail |
|---|---|
| **Scientific method** | baseline → contribution → ablation → 3–5 seeds → test on never-seen images → embedded → statistical analysis |
| **No data leakage** | Test images never touch train/val, not even through SAM 2 pseudo-labels or augmentations |
| **Reproducibility (4 pts)** | Fixed seeds, `requirements.txt` with versions, `params.yaml`, one command to retrain |
| **Declare everything** | External data (e.g. BePLi v2), teacher models and their public weights, the board used |
| **Honest results** | Report mean ± std, failures and limits; no cherry-picked seeds |
| **AI tools** | Code written with AI assistants is reviewed and understood by its owner |
| **Report (≤ 10 pages)** | Method, results, statistical analysis, limits |
| **Pitch (5 min)** | Problem → method → ablation → embedded numbers → sim demo |

---

## 4. Timeline (23 h)

| Time | Rayen | Ayoub | Wali |
|---|---|---|---|
| **D1 13:00–15:00** | R1–R3: stats, balancing, frozen test split | A1: board setup | W1: board + wattmeter; W2 start world |
| **15:00–18:00** | R4: baseline training | A2–A3 with the baseline (pipeline ready early) | W2–W3: world + drone |
| **18:00–22:00** | R5: SAM 2 masks + small-object trick | A6: n8n agent driving Rayen's runs | W4: survey path (A\* / coverage from Rayen) |
| **22:00–02:00** | R6 ablation + **1st submission** | A4–A5 energy & quantization on the baseline | W5: ROS 2 inference node |
| **D2 02:00–06:00** | R7: seeds (parallel GPUs) · R9 2nd family | A7: Pareto curve | W5–W6: mission video; report pages |
| **06:00–08:30** | R8: final test JSON · **freeze best model** | Export final model + full benchmark | Help with measurement rehearsal |
| **09:00–12:00** | Report | **Jury measurement (15 min)** | Pitch slides |
| **12:00–13:00** | **Upload all deliverables** | | |
| **13:00–16:00** | **Pitch** | | |

**Sleep in shifts:** keep at least one GPU training at all times.

---

## 5. Deliverables checklist (one compressed folder)

- [ ] `NomEquipe_predictions.json` (COCO JSON with masks) on the team Google Drive
- [ ] Model `.pt` + `.onnx`
- [ ] Code + params file + versions + seeds
- [ ] Report PDF (≤ 10 pages) with the exact board model, memory and model format
- [ ] AI-agent workflow diagram (n8n)
- [ ] Results of the 3–5 seeds on the test set
- [ ] Accuracy–latency–energy (Pareto) curve
- [ ] Bonus: multi-architecture table + UAV simulation video

---

## 6. Repo structure

```
/data        Rayen — stats, balancing scripts, split lists (no images in git)
/train       Rayen — baseline, SAM2 pseudo-labels, final model, seeds
/eval        Rayen — ablation, test predictions, COCO JSON
/deploy      Ayoub — export, benchmark, energy scripts, demo UI
/agent       Ayoub — n8n workflow + logs
/sim         Wali  — Gazebo world, drone, mission, ROS 2 inference node
/report      All   — figures, tables, PDF, slides
```

---

## 7. Rules

- One person owns each file; announce changes in the group chat.
- If something blocks for more than 45 min → switch to the simpler option (e.g. `x500` instead of the custom QuadPlane, ONNX instead of TensorRT).
- A part that isn't delivered scores 0, so a simple finished version beats a perfect unfinished one.
- Tie-break = test mask mAP, then FPS level, so protect both.

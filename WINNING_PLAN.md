# GREENATHON 1.0 — Coastal-FoundationSeg · Winning Plan

**Team:** Rayen (M1 · Data & Foundation Models) · Ayoub (M2 · Training, Evaluation & Agent) · Wali (M3 · Embedded, Simulation & Demo) — swap if your skills differ.
**Written:** 5 Dec 2026, ~18:30, from the challenge spec PDF, the TUN-MED-MAR-UAV-LITTER dataset description PDF and live web research.
**Status of the sources:** references and tool facts were collected with live search on 5 Dec 2026; the second, adversarial fact-check pass was stopped to save tokens. Before quoting a number from a paper in the report, open the source once.

## 0. The plan in 10 lines

1. **Board:** Wali's phone, Redmi Note 14 Pro+ (smartphone = single-board category), TFLite FP16 on the GPU at 640×640 — see `docs/HARDWARE_SELECTION.md` and `docs/superpowers/plans/2026-12-05-phone-embedded.md`. (No Pi 5 is available; §2.2 below is kept as the reasoning for the alternatives.)
2. **Data:** Roboflow v1 only (the spec's link); leakage audit; balanced base = repeat-factor sampling + mild class weights (§2.1, M1).
3. **Baseline (P2):** YOLO11n-seg, default hyper-parameters, 3 seeds; YOLO26n-seg trained the same way (bonus row + student candidate) (§2.3).
4. **Teachers (P3):** C2 FM-CopyPaste (SAM 2.1 + DINOv2) · C3 DINOv2 → student distillation · C1 gated SAM 2.1 label audit · C4 OWLv2 hard negatives (optional) (§2.4).
5. **Proof:** ablation B → D1 → C2 → C3 (→ C4), 3–5 seeds, mean ± std, 95 % CI, Welch t-test, plus 3 generalization sets (§2.5).
6. **Scoring:** our own pycocotools evaluator = the jury's; submission #1 at 00:30 is a format check (§2.6, §6.2).
7. **P6:** n8n agent (Python fallback) runs the experiments and rebuilds the ablation table and the Pareto plot (§2.7).
8. **Bonus +10:** Pi-in-the-loop georeferenced survey with a drone swarm over a virtual beach; Blender photoreal pass if time (§2.8).
9. **Now:** send the organizers the questions in §8.
10. **Freezes:** final model 06:30 · board 08:30 · upload 12:00–13:00 · pitch 13:00.

---

## 1. Where the 115 points are — and exactly what earns each one

Legend: **M1** = Data & Foundation Models · **M2** = Training, Evaluation & Agent · **M3** = Embedded, Simulation & Demo.

| Part | Criterion (from the grid) | Pts | What we hand the jury | Owner | Ready by |
|---|---|---|---|---|---|
| **P1** | Dataset stats + balancing, distribution before/after | 2 | `figures/p1_class_balance.png` (instances & images per class, before/after) + `tables/p1_stats.csv` | M1 | Sat 20:15 |
| | Test set never seen in train/val | 2 | `tables/p1_split_audit.csv` (exact-hash + near-duplicate audit) + frozen `splits/test_manifest.csv` | M1 | Sat 21:00 |
| | Visual mask-quality check | 1 | `figures/p1_mask_qc_grid.png` + SAM 2 vs polygon IoU histogram + list of fixed labels | M1 | Sat 23:00 |
| **P2** | Baseline from the 8 families, no foundation model | 3 | YOLO11n-seg, default hyper-parameters, our balanced data, 3 seeds | M2 | Sat 23:00 |
| | Validation results + justified network/size/hyper-params | 2 | Table + 5-line justification (Pi latency, 640 = jury input, epoch budget) | M2 | Sat 23:30 |
| **P3** | ≥ 1 foundation-model method implemented | 6 | FM2 (SAM 2 pseudo-annotation for copy-paste), FM3 (DINOv2 → student distillation), FM4 (open-vocabulary detector) | M1 | Sun 01:00 |
| | Mask-mAP gain vs P2 (≥+5 → 6 · +2…+5 → 4 · 0…+2 → 2) | 6 | Test mask mAP50-95, mean over seeds, student vs baseline, same budget | M2 | Sun 06:30 |
| | Generalization on never-seen images | 4 | Official test + near-duplicate-free subset + cross-domain set | M1/M2 | Sun 07:00 |
| | Ablation table, gain of each contribution | 5 | `tables/p3_ablation.csv` built automatically by the agent | M2 (data) + M3 (agent) | Sun 07:00 |
| | 3–5 seeds, mean ± std | 4 | `results/seeds_test.csv` + 95 % CI + Welch t-test | M2 | Sun 07:00 |
| | Originality: drone-image justification + state of the art | 5 | Report §2–§4 (nadir view, small objects, Posidonia/sand/rock backgrounds, long tail) | M1 | Sun 09:00 |
| **P4** | Test mask mAP50-95 (rank: 7 · 5 · 4 · 2) | 7 | `NomEquipe_predictions.json` from the final student | M2 | Sun 06:30 (final ≤ 11:30) |
| | Test mIoU | 3 | Our mIoU script + number in the report | M2 | Sun 07:00 |
| **P5** | Export to a board format | 3 | `.onnx` + NCNN (FP16) folder | M3 | Sat 22:00 (pipeline) / Sun 06:45 (final) |
| | Runs on the board | 3 | Live run in the slot + video backup | M3 | Sun 08:30 |
| | FPS level (6 · 4 · 2 · 1) | 6 | `bench_pi.py` output at 640×640 | M3 | Sun 08:30 |
| | Latency p50 / p95 (4 · 2 · 1) | 4 | Same script (per-image timings, warm-up excluded) | M3 | Sun 08:30 |
| | RAM + model size (MB) | 3 | Peak RSS + size on disk | M3 | Sun 08:30 |
| | Power W, J/image, FPS/W with USB wattmeter | 5 | Meter photo/video + `energy.csv` (idle and load) | M3 | Sun 08:30 |
| | Temperature + throttling | 2 | 5-min soak: temp/clock/throttle log + plot | M3 | Sun 08:00 |
| | Accuracy kept after FP16/INT8 (mAP loss) | 2 | FP32 vs FP16 (vs INT8) mask mAP on val/test | M3 | Sun 07:30 |
| | MACs/FLOPs + params | 2 | `model.info()` + convention stated (MACs = FLOPs/2) | M3 | Sat 22:00 |
| **P6** | Agent launches experiments + logs params | 4 | n8n workflow driving `run_exp.py` | **M3** | Sun 01:00 |
| | Automatic metrics + ablation building | 3 | `make_ablation.py` node | **M3** | Sun 04:00 |
| | Automatic accuracy–latency–energy Pareto + workflow diagram | 3 | `pareto.py` node + n8n canvas export | **M3** | Sun 07:30 |
| **P7** | Code, params, versions, seeds | 4 | Repo + `params_versions/` + one-command reproduce | M2 | Sun 11:00 |
| | Report ≤ 10 pages | 3 | PDF that mirrors the grading grid | M1 (lead) | Sun 11:30 |
| | 5-min pitch with demo | 3 | Deck + Pi live demo + mission video | M3 (lead) | Sun 12:45 |
| **Bonus** | Multi-architecture comparison, same conditions | +5 | YOLO11n-seg vs YOLO26n-seg (+ YOLO12n-seg / RF-DETR-Seg if time), same data/epochs/seeds/eval | M2 | Sun 06:00 |
| | Simulated UAV mission close to reality | +10 | Lawnmower mission at survey altitude, Pi in the loop, litter map + video | M3 | Sun 07:00 |

**Order of value per hour of work:** P5 basics (cheap, 30 pts) → P3 process points (seeds/ablation/generalization: 13 pts that do not depend on the gain) → P1/P2 (10 pts, quick) → bonus sim (+10) → P6 (10) → mAP gain (6) and P4 rank (7).

---

## 2. The solution, backed by research

Every choice below is backed by a source in §7 (keys in square brackets). Facts about tools were checked live on 5 Dec 2026.

### 2.1 Data reality check (before any training)

| Source | Images | Split train / val / test | Notes |
|---|---|---|---|
| **Roboflow v1** (the link in the spec) [Aouadi2025RoboflowV1] | 9,539, already 640×640 (auto-orient + stretch, no augmentation) | 7,624 / 475 / 1,440 | Class list has the typo `Cardboar`. Class order = the PDF order (0 Cardboard … 6 Wood) |
| **Kaggle / Zenodo / HF** (the description PDF) [Seddik2026TUNMED] | 10,397 | 9,667 (augmented) / 551 / 179 | The organizers' benchmark (YOLO11n-seg 87.0 mask mAP50-95) used this 179-image test |

- **The two releases do not share a split.** Use **one** source for everything. Default = **Roboflow v1**, because the spec names it and its COCO export is the most likely jury ground truth. Ask the organizers which test set is scored (§8 Q1). If they answer "the Kaggle 179", switch before the first training run, not after.
- **Leakage is a real risk.** File names show 50 %-overlap video patches (320-px grid), DJI photo tiles, `-Copie` copies, and one name twice inside valid. Near-duplicates inflate test scores (9–14 % relative drop after purging in [Barz2020ciFAIR]; same effect on video-derived detection data in [Figueiredo2024VideoLeak, Glazner2025FindLeak]). Group images by source frame/tile, then pHash + DINOv2 cosine, and report a near-duplicate-free test subset (§2.5).
- **Licence:** treat the data as non-commercial (CC BY-NC 4.0 in the PDF and on HF; CC BY 4.0 on Roboflow/Kaggle). Cite the Zenodo DOI 10.5281/zenodo.21965497.
- **What the score already looks like:** mask mAP50 ≈ 99 and mask mAP50-95 ≈ 85–87 on the published split. The split is near-saturated, so the remaining points sit in **high-IoU mask quality** and the **rare classes** (Other, Wood, Glass, Fabrics). mAP is a mean over 7 classes, so one point on Wood is worth as much as one point on Plastic, which has 7× more instances.

### 2.2 Board and runtime → P5 (30 pts)

> **Update 5 Dec:** the team owns no Pi/Jetson/Hailo → the jury board is the **smartphone** (`docs/HARDWARE_SELECTION.md`). The Pi 5 analysis below remains valid if a Pi turns up.

**Decision: Raspberry Pi 5 (single-board-computer category)**, Active Cooler, official 27 W USB-C PSU through an inline USB-C PD meter. Model exported to **NCNN FP16** at 640×640.

| Why | Evidence |
|---|---|
| NCNN is the fastest Pi 5 runtime | Ultralytics Pi 5 benchmark: YOLO26n (detect, FP32, 640) 67 ms with NCNN vs 126 ms ONNX, 105 ms OpenVINO [UltralyticsRPi2026] |
| Segmentation costs ~1.4–1.7× detection | YOLO26n-seg 9.3 vs 5.5 GFLOPs; YOLO11n-seg 9.8 vs 6.5 [UltralyticsSegment2026] |
| Expected level | No published Pi 5 segmentation timing exists. Estimate 7–10 FPS at stock clocks → **level 2 near-certain**; **level 1 (≥ 10 FPS, p95 < 150 ms)** needs the cooler, an overclock (`arm_freq=2800–3000`), lean post-processing and zero throttling. **Measure tonight (Gate 1).** |
| Why not the ESP32-S3 | ESP-DL has no segmentation; YOLO11n *detection* takes ≈ 5.6 s per 640 frame → microcontroller level 4 [EspressifCocoDetect] |
| Why not a Jetson / phone | Jetson Orin Nano is powered by a barrel jack (USB-C is data only) so a USB wattmeter cannot sit in the power path; a phone's USB meter mostly measures battery charging |
| Hailo AI HAT (only if owned) | ~40 FPS YOLO11n-seg, −1.6 pp mask mAP, but the compiler needs x86 Linux with ≥ 16 GB RAM, no YOLO26-seg, and the category must be confirmed by the organizers (§8 Q5) |

**Quantization (2 pts):** Ultralytics NCNN export is FP16 only (`quantize=16`; `quantize=8` is rejected). Get the INT8 data point from **ONNX Runtime static INT8** on the Pi (Cortex-A76 has SDOT; Arm measured INT8 YOLOv8s 2.23× faster at −0.45 mAP). Do **not** use OpenVINO INT8 on the Pi (it runs in simulation mode on Arm). Theory: [Jacob2018IntegerQuant, Nagel2021QuantWhitePaper].

**Measurement method:** MLPerf single-stream style [Reddi2020MLPerfInference]: warm-up, then ≥ 1,024 images over ≥ 60 s, p50/p95/p99, FPS; peak RSS and size on disk; power at the PSU input idle and loaded ≥ 60 s each; J/image = W / FPS, FPS/W = FPS / W [Tschand2024MLPerfPower]; temperature, ARM clock and `vcgencmd get_throttled` at 1 Hz [RPiDocsVcgencmd]. Ultralytics GFLOPs = 2 × MACs.

### 2.3 Baseline and student → P2 (5 pts), bonus (+5)

| Family | Segmentation today? | Use |
|---|---|---|
| 1 · YOLO11-seg | Yes. n: 32.0 COCO mask mAP, 2.9 M params, 9.8 GFLOPs | **P2 baseline** (best on this dataset: 87.0 [Seddik2026TUNMED]); student candidate |
| 2 · YOLO26-seg | Yes. n: 33.9 mask mAP, 2.7 M, 9.3 GFLOPs, ~19 % faster than YOLO11n-seg on CPU [Jocher2026YOLO26] | Student candidate (speed); bonus row |
| 3 · YOLOv12-seg | Seg weights only in the authors' Seg branch; Ultralytics warns about unstable training | Bonus row if time |
| 8 · RF-DETR Seg | Yes (SegNano 40.3 AP at 312 px) but resolution must be a multiple of 12 (640 not allowed) and slow on CPU [Robinson2026RFDETR] | Bonus row only (GPU), not for the Pi |
| 4 · YOLOv13, 5–7 · RT-DETRv2 / D-FINE / DEIM | Detection only; adding a mask head in < 18 h is not realistic | Excluded, with this reason in the report |

- **Baseline (P2):** YOLO11n-seg, default hyper-parameters, our balanced data, same fixed epoch budget `E` for every run, 3 seeds. Also train YOLO26n-seg the same way: it is both the comparison row and a student candidate.
- **Student:** the n-seg model that reaches the best FPS level on the Pi with the best **seed-averaged val** mask mAP. On TUN-MED the organizers found YOLO11n-seg > YOLO26n-seg; on another beach dataset PLAS-Net found the opposite [Liu2026PLASNet]. The ranking depends on the dataset, which is exactly what the multi-architecture bonus measures.
- **Pin one toolchain everywhere** (Kaggle, laptop, Pi): `ultralytics==8.4.227` (latest on 4 Dec 2026). 2026 API changes that break older tutorials: export precision is `quantize=16` / `quantize=8` (`half` / `int8` deprecated since 8.4.80); YOLO26 `val`/`predict` default to the one-to-many head + NMS (`nms=False` = NMS-free head, 0.6–0.8 mAP lower on COCO); `multi_scale` is a float; `optimizer='auto'` picks AdamW or MuSGD.

### 2.4 Foundation-model contributions → P3 (30 pts)

Each row is one ablation step (§5 M2.8). All add **zero inference cost** on the Pi.

| ID | Method | Teacher | Drone-image problem it targets | Evidence | Expected effect |
|---|---|---|---|---|---|
| **B** | Balanced base: offline repeat-factor sampling (duplicated lines in the train `.txt` are kept by Ultralytics) + mild class weights (`cls_pw`) | — | Plastic ≈ 50 % of instances | RFS r(c) = max(1, √(t/f(c))) [Gupta2019LVIS]; `cls_pw` (v8.4.37) [UltralyticsClsPw2026] | Mandatory (P1). Helps rare-class recall; resampling alone barely moves mAP50-95 |
| **D1** | Nadir D4 augmentation: 90° rotations + both flips | — | Top-down view has no "up" | Standard for nadir/remote-sensing imagery | Small, cheap; not an FM method (control row) |
| **C2** | **FM-CopyPaste**: rare-class instances cut out (polygon mask; SAM 2.1 only to reject bad polygons), pasted where **DINOv2** says the background matches (sand on sand, Posidonia on Posidonia), random 0–360° rotation, 0.85–1.15 scale | SAM 2.1 + DINOv2 | Long tail; small objects; context | Copy-paste +3.6 mask AP on LVIS rare classes [Ghiasi2021CopyPaste]; +6.5 long-tail [Zhao2023XPaste]; context-aware placement [Dvornik2018Context]; small-object pasting [Kisantal2019SmallObjAug]; maritime tool [RuizPonce2023POSEIDON] | **Largest expected gain**, mostly on Wood/Other/Glass |
| **C3** | **DINOv2 → student feature distillation** pre-stage with LightlyTrain (`method="distillation"`, teacher **`dinov2/vits14` set explicitly** — default is DINOv3 since v0.15), then normal fine-tuning | DINOv2 | Few examples per rare class; domain shift between flights | DINOv2→YOLOv8m: +1.1 mAP50-95 with full data, ≈ +5 at 10-shot [Fourret2025DINOv2YOLO]; same idea in [Ranzinger2024AMRADIO, Liao2025RTDETRv4]; teacher [Oquab2023DINOv2] | +0.5–1.5; larger on the never-seen subset. Not guaranteed [Faber2024DINOv2FairMOT] → keep only if val improves |
| **C1** | **Gated SAM 2.1 audit of train polygons**: box-prompt SAM 2.1, compare with the polygon, fix only clear label errors, never replace wholesale | SAM 2.1 | Annotation noise hurts high-IoU AP | [Ravi2024SAM2]; box-prompted SAM scores lower AP than supervised models against polygon GT even when humans prefer SAM masks [Kirillov2023SAM]; SAM is weak on transparent/camouflaged objects (glass, buried litter) [Ji2023SAMNotPerfect]; refinement method [Lin2025SAMRefiner] | Uncertain sign → also feeds the P1 mask check (1 pt) |
| **C4** | **Open-vocabulary hard negatives** (optional): baseline false positives labelled by OWLv2 against "posidonia seagrass, seaweed, shell, stone, footprint, shadow"; confirmed crops added as 5–10 % empty tiles | OWLv2 (+ SAM 2) | Background look-alikes on beaches | [Minderer2023OWLv2]; hard-example mining [Shrivastava2016OHEM]; zero-shot open-vocabulary pipelines are too weak to deploy themselves [Wang2024ZeroShotDebris] | Fewer false positives → precision at high IoU |

**Be honest about the gain.** The published baseline is ≈ 87 on a near-saturated, probably leaky split. Realistic total teacher gain: **+0.5 to +2 mask mAP50-95** on the official test (2–4 of the 6 "gain" points), more on rare classes and on the leakage-free subset. The other **19 P3 points** do not depend on the gain size: method implemented (6), generalization (4), ablation (5), seeds (4) — plus originality (5). Secure those first.

**Optional booster (not an FM method):** Ultralytics native same-family distillation (`distill_model=yolo11s-seg-best.pt`, `dis=6.0`): neck-feature MSE, student exported alone, +0.6–1.0 mAP on COCO detection; teacher must be the same family, task and data [UltralyticsKD2026].

**Originality story (5 pts)** — no 2024–2026 drone-litter paper using SAM 2 or DINOv2 *as a teacher* was found; the closest works are PLAS-Net (UAV beach-litter instance segmentation, YOLO26n-seg) [Liu2026PLASNet], CoastalLitterNet (binary segmentation on TUN-MED, 189 GFLOPs) [Liu2026CoastalLitterNet] and SAM supervision for UAV targets [Tran2026SAMSupervision]. Our angle: *teachers fix what nadir beach imagery breaks* (tiny rare objects, look-alike backgrounds, noisy polygons, flight-to-flight shift) and the student stays a 3 M-parameter model that runs on a Pi.

### 2.5 Generalization and external data → P3 (4 pts)

| Set | What | Why |
|---|---|---|
| **G1** | Official test split, untouched | What the jury scores |
| **G2** | `test_clean`: G1 minus images whose source frame/tile appears in train/val or with pHash Hamming ≤ 10 / DINOv2 cosine ≥ 0.95 to any train/val image | True "never-seen" images [Barz2020ciFAIR, Glazner2025FindLeak, Pizzi2022SSCD] |
| **G3** | **UAVVaste** (drone, COCO masks, CC BY 4.0, 3.0 GB; urban/park scenes) scored class-agnostic (`useCats=0`) | Cross-domain, declared as external data [Kraft2021UAVVaste] |
| G4 (optional) | BePLi v2 (ground-level photos, COCO RLE masks, Plastic only, CC BY-NC-SA, 8 GB) | Viewpoint shift [Hidaka2023BePLiv2] |

### 2.6 Evaluation and submission → P4 (10 pts)

- Score **everything** with our own `pycocotools` `COCOeval(iouType="segm")` on **native-resolution** masks. Ultralytics' printed mask mAP uses 1/4-resolution masks unless `save_json=True`, and older versions differed from pycocotools by up to 2.7 % [Robicheaux2025RF100VL, Jocher2026-pycocotools]. Re-measure the 87.0 baseline the same way before claiming a gain.
- Predictions at `conf=0.001`, `max_det=100` — AP never drops when low-score detections are added [COCO-DetectionEval].
- Ultralytics writes `category_id = class + 1` and `image_id = file stem` → **remap** through the GT `file_name → id` table. Roboflow COCO exports use id 0 for the super-category and 1..7 for classes [RoboflowCOCOid0].
- Compressed RLE (`pycocotools.mask.encode` on Fortran-ordered uint8, `counts` decoded to str); `size` = original image size, or IoU silently becomes −1 → 0 AP [Lin-cocoapi].
- mIoU: semantic rasterisation (highest score painted last), TP / (TP + FP + FN) accumulated over the dataset [Everingham2010VOC, Cordts2016Cityscapes], threshold chosen on val; report with and without background. Ask the organizers which definition they use (§8 Q3).

### 2.7 AI agent → P6 (10 pts)

- **Orchestrator:** n8n, self-hosted on the laptop (`npx n8n` or Docker). An Execute Command node runs `python train/run_exp.py --exp <row> --seed <s>` locally, or pushes a Kaggle kernel (`kaggle kernels push`, then `status` / `output`). If the Execute Command node is missing (newer n8n versions can disable it), enable it in the n8n settings or use the Python fallback.
- **Loop:** queue of (ablation row × seed) → run → each run writes `results/<exp>_s<seed>.json` (params, versions, git hash, metrics) → `agent/make_ablation.py` rebuilds the ablation table (mean ± std, Δ, p-value) → `agent/pareto.py` draws accuracy–latency–energy and marks the non-dominated points (Appendix A `pareto_mask`) using the Pi numbers from M3.
- **Diagram:** export the workflow JSON + a canvas screenshot (`agent/workflow_diagram.png`) — that is the P6 deliverable.
- **Fallback (cut line 00:30):** `agent/agent.py` runs the same queue with `subprocess`; n8n then only triggers it once for the demo and the diagram.
- **Statistics (P3 rigor, 4 pts):** per configuration mean, sample std (ddof = 1), 95 % CI = mean ± t·std/√n (t = 4.303 for n = 3, 2.776 for n = 5), Welch t-test baseline vs student; matched seeds also allow a paired test.

### 2.8 Simulated drone mission → bonus (+10)

**Tier 1 (guaranteed, 3.5–4 h, M3): protocol-faithful, georeferenced flyover with the Pi 5 in the loop.**
1. Virtual beach = a mosaic of **never-seen test images** anchored at a real dataset GCP (e.g. Chebba CHE-GCP01, 35.24100 N 11.14150 E).
2. Boustrophedon (lawnmower) plan computed from the camera footprint and overlap [Cabreira2019CPP, Choset2000BCD]. Protocol from the literature: nadir, ≤ 2 m/s, ≥ 60 % side / ≥ 75 % front overlap [Martin2018UAV]; GSD = H·sensor_width / (image_width·f), target 0.5–1.25 cm/px, minimum detectable size ≈ 4–5 px × GSD [Andriolo2023GSD]. Fly inside the **training altitude band (3–7 m)** so object size matches the training data; add one 10 m run to show the altitude effect.
3. Realistic noise: GPS (±1.5 m horizontal, ±0.5 m vertical), altitude and yaw jitter, motion blur from speed × exposure.
4. Frames streamed to the Pi 5 running the final NCNN model. **Swarm:** split the beach into N strips, one virtual drone per strip, all feeding the same map.
5. Georeference each detection (GSD → metres → WGS84, rotated by yaw) [Pfeiffer2023Electronics]; de-duplicate objects seen in overlapping frames [Andriolo2022BLFL].
6. Output what a real survey reports: **litter density per class per zone** vs ground truth, count and localisation error, real-time margin (FPS needed vs FPS achieved), energy per m² (J/m²).

**Tier 2 (if time):** (2b) photoreal Blender flyover over the team's 2,400 m `beach_trash_sim_large.blend`. Render nadir frames along the same path with Cycles; the per-class `pass_index` gives ground-truth masks for free. (2a) Replace the scripted path with ArduPilot SITL (Mission Planner → Simulation on Windows). **Do not attempt tonight:** PX4 + Gazebo Harmonic + ROS 2 camera world, AirSim/Colosseum (archived / UE5), custom QuadPlane SDF.

**Pitch:** 60–75 s split-screen video: the Pi feed with masks and FPS / W / °C on the left, a map filling with geotagged detections on the right, then a results card.

---

## 3. Team split, timeline and gates

### 3.1 Roles

| Member | Owns | Main parts | Needs from others |
|---|---|---|---|
| **M1 — Data & Foundation Models** | `data/`, `fm/` | P1, P3 methods (FM2, FM3, FM4), generalization sets, report lead | GPU slot for SAM 2 / DINOv2 (local RTX 3050 or Kaggle) |
| **M2 — Training, Evaluation & Agent** | `train/`, `eval/` | P2, P3 runs/seeds/ablation/statistics, P4 JSON + mIoU, multi-architecture bonus, deliverables zip | Balanced data from M1 (20:15), configs from M1 (FM2/FM3) |
| **M3 — Embedded, Simulation, Agent & Demo** | `deploy/`, `sim/`, `agent/`, `pitch/` | P5 (all 30 pts), **P6 AI agent (all 10 pts)**, UAV mission bonus, pitch + live demo, jury slot | Checkpoints from M2 (any at 22:00, final at 06:30) |

Suggested names from the README (swap if your skills differ): **M1 = Rayen**, **M2 = Ayoub**, **M3 = Wali**.

### 3.2 Hour-by-hour timeline (local time)

| Time | M1 — Data & FM | M2 — Training, Eval & Agent | M3 — Embedded, Sim & Demo |
|---|---|---|---|
| **Sat 19:00–20:15** | Download (Roboflow v1 + Kaggle), stats, exact/near-duplicate audit, **balanced_v1** | Repo skeleton, pinned env, `run_exp.py`, Kaggle notebook template, smoke-test 1 epoch | Pi 5 OS + Python + NCNN; benchmark **pretrained** yolo11n-seg & yolo26n-seg at 640 |
| **20:15 — Gate 1** | Hand over balanced_v1 | Pick E (epochs) from the smoke-test speed | Report Pi latency → pick the student family |
| **20:15–23:00** | SAM 2 audit (P1 QA) → FM2 bank + paste generator | **Launch baseline seeds 0/1/2** + YOLO26n-seg seeds 0/1/2; eval pipeline (COCO JSON, mIoU, stats) | Export pipeline (ONNX, NCNN FP16, INT8 try), `bench_pi.py`, power-meter protocol, thermal soak |
| **23:00 — Gate 2** | FM2 data ready | Baseline val results; P2 table | Bench works end-to-end on a real checkpoint |
| **23:00–01:00** | FM3 DINOv2 distillation pre-stage; FM4 if ahead | Launch ablation rows (seed 0); **Submission #1** (baseline, format check) | **n8n agent online** (drives M2's run queue) + ablation builder |
| **01:00 — Gate 3** | — | Pick the final recipe on **val**; launch final seeds 0–4 + missing ablation seeds | — |
| **01:00–04:00** | **Sleep 01:00–04:00** | Statistics + per-class tables; **sleep 02:30–05:30** | Sim Tier 1 (mission generator + flyover → Pi-in-the-loop run); agent keeps runs going |
| **04:00–06:30** | Generalization sets, report §2–§4 + figures | (05:30) collect seeds, stats, choose final checkpoint on val | **Sleep 04:00–07:00** |
| **06:30 — Freeze 1** | — | **Final model frozen** → test predictions → **Submission #2** | — |
| **06:30–08:30** | Report results sections | Generalization + tables | (07:00) final export + full bench + energy + thermal → **Pareto with board numbers** |
| **08:30 — Freeze 2** | — | — | Board frozen: model, script, meter, cooler, spare SD card |
| **09:00–12:00** | Report PDF (≤ 10 p) | Deliverables zip draft (10:00), final (12:15); Submission #3 only if better (≤ 11:30) | **Jury slot (15 min)** + pitch deck + demo video |
| **12:00–13:00** | Upload check | **Upload everything**, verify the Drive copy opens | Pitch rehearsal ×2 |
| **13:00–16:00** | Pitch Q&A on method | Pitch Q&A on results | **Pitch + live demo** |

**Never let a GPU idle.** Before anyone sleeps, the run queue must hold at least 3 h of work.

### 3.3 Gates and cut lines (decide fast, never debug past a cut line)

| Gate / cut line | Decision rule |
|---|---|
| **Gate 1 (20:15)** student family | Take the family whose **pretrained** NCNN model is fastest on the Pi at 640 **and** reaches FPS level 1–2; tie → YOLO11n-seg (best published mask mAP on this dataset). |
| **Gate 1** epochs E | E = the largest value with one run ≤ 75 min on a Kaggle T4 (measure in the smoke test); same E for every run in the ablation. |
| **Gate 2 (23:00)** | If balancing or FM2 is not ready → baseline uses repeat-factor balancing only; FM2 drops to "if time". |
| **Gate 3 (01:00)** | Keep a contribution only if its seed-0 row beats the row before it on **val** mask mAP50-95; otherwise it stays in the ablation as a negative result. |
| FM3 cut line | If the distillation pre-stage does not train cleanly by **00:30** → drop it (FM2 + FM4 still give ≥ 1 FM method). |
| n8n cut line | If n8n cannot run commands by **00:30** → drive the same scripts from `agent/agent.py` and keep n8n only for the diagram + one demo run. |
| Board cut line | If NCNN fails on the Pi by **22:30** → ONNX Runtime CPU (slower but always works). |
| Sim cut line | If Tier 1 is not producing frames by **03:30** → mission video from the test images + litter map only. |

---

## 4. Risks and fallbacks

| Risk | Early signal | What we do |
|---|---|---|
| The scored test set is not the split we trained on | Organizers' answer to §8 Q1 | Ask now; build COCO GT for both releases; switch before the first long run |
| Submission scores 0 (ids, mask size, format) | `check_submission.py` fails | Submission #1 at 00:30 as a format check; ask the organizers to confirm it parsed (§6.2) |
| Pi 5 below 10 FPS / p95 above 150 ms | Gate 1 benchmark (20:15) | Cooler + overclock, lean post-processing, YOLO26n-seg; accept level 2 rather than shrink the model |
| No teacher gain on the official test | Gate 3 (01:00) val rows | Report it honestly; the 19 process points (method, generalization, ablation, seeds) plus originality still count; show gains on rare classes and on G2 |
| Leakage inflates our numbers | M1.3 audit | Report G1 and G2 side by side; never select on test |
| GPU time runs out | Smoke test (M2.3) | Fixed epoch budget `E` for every run; Kaggle 2×T4 in parallel with the laptop; never leave a GPU idle |
| n8n cannot run commands | 00:30 cut line | Python agent; n8n kept for the diagram and one demo run |
| Simulation not producing frames | 02:30 cut line | Mission video from test images + litter map only |
| Board throttles during the jury slot | Thermal soak (M3.6) | Cooler fitted, soak log ready, freeze at 08:30, spare SD card |
| A teacher outside the spec's list slips in (e.g. DINOv3 as LightlyTrain's default, SAM 3) | Config review | Set `dinov2/vits14` explicitly; ask the organizers before any other model (§8 Q5) |

---

## 5. Step-by-step task guide

Conventions: every command runs from the repo root. `E` = epoch budget fixed at Gate 1. `SPLITS` = `train/valid/test` of **Roboflow v1** (§2.1) unless stated. Every run writes `results/<exp>_s<seed>.json`; nothing else counts as a result.

### Repo layout (create at 19:00)

```
data/      make_stats.py · audit_splits.py · make_balanced.py · yolo2coco.py   (M1)
fm/        sam2_audit.py · fm2_copy_paste.py · fm3_distill.py · fm4_hard_neg.py (M1)
train/     run_exp.py · configs/*.yaml · kaggle_template.ipynb                (M2)
eval/      evaluate.py · miou.py · stats.py · check_submission.py · predict_json.py (M2)
agent/     n8n_workflow.json · agent.py · make_ablation.py · pareto.py        (M3)
deploy/    export.py · bench_pi.py · temp_logger.py · energy.py               (M3)
sim/       make_world.py · fly_mission.py · litter_map.py                     (M3)
llm/       ingest.py · vdb.py · priority.py · report.py (qwen3:4b, RAG)       (M3)
sim_gazebo/ worlds · models · controller (PID) · tools                     (M3)
results/   <exp>_s<seed>.json · seeds_test.csv · ablation.csv · pareto.csv
figures/   tables/   params_versions/   report/   pitch/
```

### M1 — Data & Foundation Models

**M1.1 Download and integrity (Sat 19:00–19:30)**
- [ ] **Single source = Roboflow v1** (the challenge link, §2.1): export **YOLO segmentation** and **COCO segmentation** zips (Roboflow UI → Download Dataset → format). Keep the COCO `test/_annotations.coco.json`: it is the most likely jury ground truth.
- [ ] Check counts (Roboflow v1: 7,624 / 475 / 1,440, all 640×640) and write them down.
- [ ] Kaggle release (`kaggle datasets download -d moatazharrazi/tun-med-mar-uav-litter -p raw --unzip`) is a **different split** (179-image test). Use it only if the organizers say its test is the scored one (§8 Q1); then rename its folders to ASCII (`base2_aug`, `base1_orig`) because the accented names with spaces break shell scripts and Kaggle paths.
- Done when: `tables/p1_counts.csv` exists and every mismatch is written down.

**M1.2 Statistics "before" (19:30–19:45)** → P1 (2 pts, part 1)
- [ ] Per split: images, instances per class, images containing each class, instances per image, empty images, object area (% of image, log histogram).
- Done when: `tables/p1_stats.csv` + `figures/p1_class_balance_before.png`.

**M1.3 Split and leakage audit (19:45–20:30)** → P1 (2 pts) + P3 generalization
- [ ] Exact duplicates: md5 across train/valid/test → must be 0.
- [ ] Near duplicates (frames come from video): `imagehash.phash` Hamming distance and DINOv2 CLS cosine between every test image and every train/valid image.
- [ ] Policy (write it in the report): drop from **train** any image that is an exact or near-exact copy (pHash ≤ 4) of a val/test image; keep the official test untouched; define `test_clean` = test images with no near-duplicate in train/valid (pHash > 10 **and** cosine < 0.95) → generalization subset G2.
- [ ] Freeze `splits/test_manifest.csv` (file, md5, size). Test images are used only by `eval/` and `predict_json.py`.
- Done when: `tables/p1_split_audit.csv` + a figure of 6 near-duplicate pairs.

**M1.4 Mandatory balancing → `balanced_v1` (19:45–20:15)** → P1 (2 pts, part 2)
- [ ] Source = Roboflow v1 `train` minus the leaked images from M1.3.
- [ ] Repeat-factor sampling (LVIS): per class `r_c = max(1, sqrt(t / f_c))` with `f_c` = fraction of train images containing class c; per image `r = max_c r_c`; stochastic rounding with seed 0. Start with `t = 0.3`; raise it until the rarest class appears in ≥ 40 % as many images as Plastic. Report the final `t`.
- [ ] Every extra copy is a **new** image: random `rot90` k ∈ {0,1,2,3} + random flips + photometric jitter (HSV, brightness/contrast, slight blur). Transform polygons with the tested functions in Appendix A.
- [ ] `valid/` and `test/` are the untouched originals. Write `data/balanced_v1.yaml` (7 class names in the dataset order).
- [ ] Charts "after" next to "before" + imbalance ratio (max/min instances) before/after.
- Done when: `figures/p1_class_balance.png` and M2 can launch the baseline (Gate 1).

**M1.5 SAM 2 label audit (20:30–21:30)** → P1 visual check (1 pt) + FM2 filter
- [ ] For every train instance: polygon → mask, box → SAM 2.1 mask, IoU(SAM, polygon). Use the Ultralytics wrapper (`SAM("sam2.1_b.pt")`, `bboxes=`), one image at a time with all its boxes.
- [ ] `figures/p1_sam2_iou_hist.png` + `figures/p1_mask_qc_grid.png` (the 40 lowest-IoU instances: crop, polygon, SAM mask) + 24 random instances per class.
- [ ] Fix only obvious **train** label errors (log each in `tables/p1_label_fixes.csv`); never edit val/test.

**M1.6 FM2 — SAM 2-audited, DINOv2-placed rare-class copy-paste (21:30–00:00)** → P3
1. Instance bank (train only): keep instances with IoU(SAM 2, polygon) ≥ 0.6 (the rest are suspected label noise). Store the RGBA cut-out using the **polygon** mask (the jury scores against polygons), the class, and a DINOv2 "context" vector = mean patch token of the ring around the object.
2. Targets: classes below `0.5 × n(Plastic)` instances get pasted copies, at most 4 pastes per source instance.
3. Paste: for each target image, compute DINOv2 patch tokens (448 px → 32×32 grid) and the free area (no GT mask, dilated). Pick the location among the top-10 % patches by cosine(context, patch) — the object lands on a background like the one it came from (sand on sand, Posidonia on Posidonia). Random rotation 0–360°, scale 0.85–1.15 (3–7 m altitude band), 1-px feathered alpha, no overlap with existing objects.
4. Write new images + labels as extra training samples; originals stay.
- Done when: `balanced_fm2/` + `figures/p3_fm2_examples.png` + new per-class counts.

**M1.7 FM3 — DINOv2 → student feature distillation pre-stage (23:00–00:30)** → P3 (teacher–student)
- [ ] **Fast path: LightlyTrain** with `method="distillation"` and the teacher set explicitly to `dinov2/vits14` (its default is DINOv3 since v0.15, which is not on the spec's teacher list; check the exact call in the docs of the installed version), then fine-tune from `exported_models/exported_last.pt`. Use the manual recipe below only if LightlyTrain fails.
- [ ] Manual recipe — teacher: `torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg")`, frozen, input 448×448 → 32×32 patch tokens (384-d).
- [ ] Student: the chosen family's COCO-pretrained seg model; distil its backbone outputs at stride 16 and 32 through 1×1 conv adapters (C → 384) with a cosine loss to the teacher tokens resized to the student grid. Images: `balanced_v1/train` only, flips/rot90/colour jitter; student sees 640, teacher the same image at 448.
- [ ] 10 epochs, AdamW (backbone 1e-4, adapters 1e-3), batch 32, AMP. Adapters are dropped afterwards → zero cost on the Pi.
- [ ] Save as an Ultralytics-loadable checkpoint (`{"model": student}`) and check `YOLO("weights/fm3_init.pt")` trains for 1 epoch without NaN.

**M1.8 FM4 — open-vocabulary hard negatives (optional, only if FM2 and FM3 are done by 00:30)** → P3
- [ ] Run the seed-0 baseline on train images; collect false positives (no GT overlap, conf > 0.3).
- [ ] OWLv2 zero-shot labels each FP crop against natural confusers ("posidonia seagrass", "seaweed", "shell", "stone", "footprint", "shadow"); confirmed crops (640×640, no GT inside) are added as background images (empty label files), ≤ 10 % of train.

**M1.9 Generalization sets (04:00–05:00)** → P3 (4 pts)
- [ ] G1 = official test; G2 = `test_clean` (M1.3); G3 = a cross-domain set, declared as external data (see §2.5 for the chosen dataset), converted to COCO with a class-agnostic "litter" category.

**M1.10 Report lead (05:00–11:30)** — owns the PDF, writes §1–§4, §10, references; collects §5–§9 from M2/M3.

### M2 — Training, Evaluation & Agent

**M2.1 Environment and repo (Sat 19:00–19:30)**
- [ ] Python 3.11/3.12 venv locally; on Kaggle use the default image. `pip install ultralytics pycocotools imagehash pandas scipy matplotlib` once, then **pin** the exact versions everywhere (Kaggle, laptop, Pi): `pip freeze > params_versions/versions.txt`, `yolo checks >> params_versions/versions.txt`.
- [ ] Push the repo (public or with a token stored as a Kaggle secret) so every Kaggle run starts with `git clone` + `pip install -r requirements.txt`: no dataset uploads, the balanced data is rebuilt inside the run from the Kaggle input with a fixed seed.

**M2.2 One entry point for every run (19:30–20:15)**
- [ ] `python train/run_exp.py --exp R0_baseline --seed 0 --epochs E` reads `train/configs/R0_baseline.yaml` (model, data, overrides), trains with Ultralytics (`seed`, `deterministic=True`, `imgsz=640`, `batch=16`), then calls `eval/evaluate.py` on **val and test**, and writes `results/R0_baseline_s0.json` = {exp, seed, config, ultralytics args, versions, git hash, GPU, wall time, val metrics, test metrics, per-class AP, mIoU, params, GFLOPs}.
- [ ] Kaggle template: one notebook, two experiments at once (one per T4): `CUDA_VISIBLE_DEVICES=0 python train/run_exp.py ... &` and `CUDA_VISIBLE_DEVICES=1 python train/run_exp.py ... &` then `wait`; copy `results/*.json` + `best.pt` to `/kaggle/working`.

**M2.3 Smoke test and epoch budget (20:00–20:15)** → Gate 1
- [ ] 1 epoch on `base1_orig` with YOLO11n-seg on a T4 → seconds/epoch. Set `E` (one run ≤ 75 min). Write the choice and reason in `params_versions/params.yaml`.

**M2.4 Launch the baselines (20:15–20:30)** → P2 (5 pts) + multi-architecture bonus
| Run | Model | Data | Seeds |
|---|---|---|---|
| R0_baseline | `yolo11n-seg.pt`, all defaults | balanced_v1 | 0, 1, 2 |
| A_yolo26 | `yolo26n-seg.pt`, all defaults | balanced_v1 | 0, 1, 2 |
| R1_nadir | student family + `degrees=180, flipud=0.5` | balanced_v1 | 0 (now), 1–2 later |

**M2.5 Evaluation pipeline (20:30–23:00)** → P3/P4
- [ ] `data/yolo2coco.py`: YOLO polygons → COCO GT for val and test, with `image_id`/`category_id` taken from the Roboflow COCO export when available (same ids as the jury).
- [ ] `eval/predict_json.py --weights W --split test --conf 0.001` → Ultralytics predict (`retina_masks=True`, `imgsz=640`, `max_det=100`) → remap `image_id` / `category_id` to the GT ids (Ultralytics writes file stem and class + 1) → RLE JSON (§6.2).
- [ ] `eval/evaluate.py`: COCOeval `segm` and `bbox` → mAP50-95, mAP50, per-class AP; `eval/miou.py` (Appendix A functions) at the val-chosen threshold, report with and without background.
- [ ] `eval/stats.py`: per config mean, std (ddof = 1), 95 % CI = mean ± t(0.975, n−1)·std/√n (t = 4.303 for n = 3, 2.776 for n = 5), Welch t-test baseline vs student.
- [ ] `eval/check_submission.py` (§6.2 point 5).

**M2.6 P2 write-up (23:00–23:30)** — val table (3 seeds, mean ± std) + justification: family 1 reference with a built-in mask head; best published mask mAP on this dataset (87.0); n-size because the Pi latency measured by M3 must stay in level 1–2; 640 = jury input; default hyper-parameters because the spec wants an unmodified baseline; E = time budget (show the val curve).

**M2.7 Submission #1 (Sun 00:30)** — baseline seed-0 test JSON through `check_submission.py`, upload, ask the organizers to confirm it parsed.

**M2.8 Ablation and final seeds (23:00 → 05:30)** → P3 (ablation 5, seeds 4, gain 6)
| Row | = previous row + | Seeds |
|---|---|---|
| R0 | baseline (same family as the student) | 0, 1, 2 (+3, 4 if GPUs free) |
| R1 | nadir augmentation (DA) | 0, 1, 2 |
| R2 | FM2 copy-paste data | 0, 1, 2 |
| R3 | FM3 distillation init = **final student** | 0, 1, 2, 3, 4 |
| R4 (opt.) | FM4 hard negatives | 0 |
| LOO (opt.) | R3 without FM2 / without DA | 0 |
- [ ] Gate 3 (01:00): keep a component only if its seed-0 row improves **val** mask mAP50-95.
- [ ] Choose the final checkpoint = the R3 seed with the best **val** mask mAP50-95 (never look at test to choose).

**M2.9 Agent hand-off** — the P6 agent is owned by **M3 (Wali)** (task M3.11). M2 gives Wali the `run_exp.py` interface and the run queue by 23:00.

**M2.10 Morning outputs (05:30–07:30)**
- [ ] `results/seeds_test.csv` (every seed, every config, test metrics), `tables/p3_ablation.csv` (mean ± std, Δ vs previous row, Δ vs baseline, p-value), `tables/p3_per_class.csv`, `tables/p3_generalization.csv` (G1/G2/G3), `results/multiarch.csv`.
- [ ] Final test JSON → `check_submission.py` → **Submission #2 (06:30)**.

**M2.11 Deliverables zip (draft 10:00, final 12:15)** — §6.1 checklist, then upload and re-download once to check it opens.

### M3 — Embedded, Simulation & Demo

**M3.1 Raspberry Pi 5 setup (Sat 19:00–20:00)**
- [ ] Raspberry Pi OS 64-bit (Bookworm), Active Cooler fitted, official 27 W USB-C PSU through the inline USB-C meter.
- [ ] `python3 -m venv ~/gs && source ~/gs/bin/activate && pip install ultralytics==8.4.227 ncnn psutil` (same Ultralytics version as training; 8.4.227 = latest on 4 Dec 2026).
- [ ] Check `vcgencmd measure_temp`, `vcgencmd get_throttled`, `vcgencmd measure_clock arm`, `vcgencmd pmic_read_adc` respond.

**M3.2 Gate 1 latency (20:00–20:15)**
- [ ] On the laptop: `yolo export model=yolo11n-seg.pt format=ncnn imgsz=640 quantize=16` and the same for `yolo26n-seg.pt`; copy to the Pi.
- [ ] On the Pi: `python deploy/bench_pi.py --model yolo11n-seg_ncnn_model --n 100` and the same for YOLO26 → post p50/p95/FPS in the team chat. The fastest model that keeps the best FPS level becomes the student family.

**M3.3 Export pipeline (20:15–21:30)** → P5 export (3)
- [ ] `deploy/export.py --weights W`: `format=onnx` (deliverable), `format=ncnn quantize=16` (board; NCNN export is FP16-only), INT8 data point via `format=onnx quantize=8 data=<yaml>` run with ONNX Runtime on the Pi (§2.2). Calibrate INT8 on **train** images only. (`half` / `int8` are deprecated since Ultralytics 8.4.80.)

**M3.4 `bench_pi.py` (21:30–22:30)** → P5 FPS (6), latency (4), resources (3)
- [ ] Input: real test images letterboxed to exactly 640×640; 30 warm-up runs; then N = 300 timed runs, batch 1, `time.perf_counter()` around the full call (pre-process + inference + post-process) and Ultralytics' own `speed` split (inference only).
- [ ] Output: FPS = N / wall time, p50, p95, mean, peak RSS (`resource.getrusage(...).ru_maxrss`), model size on disk, both definitions of latency (ask the jury which one they score).
- [ ] Background thread logs temperature, ARM clock and `get_throttled` every 1 s to `thermal.csv`.
- [ ] `--meter-watts` prompt: type the meter's average → prints J/image = W / FPS and FPS/W (Appendix A).

**M3.5 Energy protocol (22:30–23:00)** → P5 energy (5)
- [ ] Idle 60 s → `P_idle`; load run ≥ 120 s → `P_load` (meter average, or 10 photos at 10 s intervals). Report gross and net (`P_load − P_idle`) J/image, FPS/W. Film the meter next to the terminal. Optional cross-check: Pi 5 PMIC rails (`vcgencmd pmic_read_adc`), logged automatically for the agent's Pareto sweep.

**M3.6 Thermal soak (23:00–23:20)** → P5 temperature (2)
- [ ] 10 min continuous inference with the cooler → plot temperature, clock, FPS vs time; report max temperature and the `get_throttled` value (`0x0` = never throttled).

**M3.7 Quantization loss and complexity (any time after 23:00, on the laptop)** → P5 (2 + 2)
- [ ] `yolo val model=<exported model> data=data/balanced_v1.yaml split=val imgsz=640` for FP32 `.pt`, NCNN FP16 and ONNX INT8 → Δ mask mAP50-95 table (repeat on test for the final model).
- [ ] `YOLO(W).info()` → parameters and GFLOPs at 640; state MACs ≈ GFLOPs / 2.

**M3.8 Simulated mission, Tier 1 (23:00–03:00) → +10 bonus** — see §2.8.

**M3.9 Final board run (07:00–08:30)** — final NCNN model, full bench, energy, soak, demo script; freeze at 08:30.

**M3.11 n8n agent (23:00–01:00, then runs all night)** → P6 (10 pts) — see §2.7. Build the n8n workflow that drives M2's `run_exp.py` queue, `make_ablation.py` and `pareto.py` (Appendix A `pareto_mask`), feed it the Pi numbers in the morning, export `agent/n8n_workflow.json` + `agent/workflow_diagram.png`. Cut line 00:30 → Python `agent/agent.py`.

**M3.12 Local LLM litter report — RAG + vector DB (background session, any time; uses `sim/` output)** → P7 demo/impact (SDG 14/15)
- [ ] `ollama pull qwen3:4b`; everything runs locally (no cloud API).
- [ ] Ingest the drone's detections (one record per object: class, confidence, mask area, lat/lon, zone, frame, timestamp — the `sim/` litter-map output now, real flights later), compute the statistics in Python (count and density per class per zone, total area, trend between flights) and a **cleaning-priority score** per zone (deterministic formula: hazard weight of the class × density × area × proximity to the water line).
- [ ] Embed the detections and a small knowledge base (class hazard notes, cleanup guidelines, SDG 14/15 context) into a local vector DB; RAG retrieves context for the zone being reported.
- [ ] `qwen3:4b` writes the report (summary, per-zone statistics table, ranked cleaning priorities with reasons). Every number in the report comes from the computed statistics, never from the LLM; a check fails the report if it quotes a number that isn't in the stats.
- Output: `llm/` code + `results/llm_report.md`. Cut line: if the LLM step fails, ship the statistics + priority table alone.

**M3.13 Gazebo PID flight simulation of our drone (background session; off the critical path)** → pitch demo + bonus realism
- [ ] Start from the CAO 14.0 stack (`D:/Projects 2026/CAO 14.0/DJI Matrice 400/gazebo_sim`: Gazebo Harmonic in WSL Ubuntu-24.04, cascaded PID, wind and gusts, tuner window, auto-tune) and port it to **our** airframe (`Cad/3D modeling/Assem2` part STLs, CFRP mass, drag from `Cad/Aero dynamic resictance/`).
- [ ] Improvements over CAO 14.0: fly the `sim/` lawnmower survey plan as waypoints (not only step tests), a nadir camera that records frames along the path, PID anti-windup + feed-forward, wind from our CFD drag, a metrics script (path-tracking error, altitude hold inside the 3–7 m band, ground speed ≤ 2 m/s, energy estimate per m²).
- Output: `sim_gazebo/` + `results/gazebo_*.csv` + `figures/gazebo_*.png` + a short screen recording for the pitch. Cut line: if Gazebo does not fly by Sun 03:30, keep the plots from whatever runs and drop the live demo.

**M3.10 Pitch and demo (09:00–12:45)** — deck (§6.4), demo video backup, A4 results card, jury slot (§6.5).

---

## 6. Deliverables guide

### 6.1 What the spec asks for → which file

| Spec wording (§7) | File in the zip | Owner | Check before upload |
|---|---|---|---|
| Prédictions … COCO JSON (masques obligatoires) `NomEquipe_predictions.json` | `NomEquipe_predictions.json` (also uploaded alone to the Drive) | M2 | `eval/check_submission.py` passes; mAP from the file equals our eval |
| Modèle (.pt et .onnx) | `model/final.pt`, `model/final.onnx` (+ `model/final_ncnn_model/`, `model/baseline.pt`) | M2/M3 | `yolo predict` on 2 images works with each file |
| Code | `code/` (repo snapshot without data and runs) | M2 | Fresh clone + `README` commands run |
| Fichier des paramètres et des versions | `params_versions/params.yaml`, `versions.txt`, `seeds.txt`, `hardware.txt`, `data_manifest.csv` | M2 | Every run in `results/` has its `args.yaml` + git hash |
| Rapport PDF ≤ 10 pages | `report/NomEquipe_report.pdf` | M1 | ≤ 10 pages including references; board declared (model, RAM, format) |
| Schéma du workflow des agents IA | `agent/workflow_diagram.png` + `agent/n8n_workflow.json` | M3 | Diagram readable at A4 width |
| Résultats des 3 à 5 entraînements (seeds) sur le jeu de test | `results/seeds_test.csv` (+ per-class) | M2 | One row per seed per model; mean ± std rows |
| Courbe précision–latence–énergie | `figures/pareto_accuracy_latency_energy.png` + `results/pareto.csv` | M3 | Produced by the agent; Pareto points highlighted |
| (Bonus) multi-architecture table | `results/multiarch.csv` + figure | M2 | Same E, seeds, data, eval for all rows |
| (Bonus) simulated mission | `sim/mission.mp4`, `sim/litter_map.png`, `sim/mission_report.json` | M3 | Video plays offline |

**Zip name:** `NomEquipe_CoastalFoundationSeg.zip` (replace `NomEquipe` with the team name everywhere, including the JSON file name). Keep it small: no datasets, no `runs/` folders except the final `results.csv`/`args.yaml` files.

### 6.2 Predictions JSON — the 10 points you can lose in one line

1. One list of detections: `{"image_id": int, "category_id": int, "segmentation": {"size": [H, W], "counts": "<RLE string>"}, "score": float}` (+ optional `"bbox": [x, y, w, h]`). `H, W` = the **original** image size.
2. `image_id` and `category_id` must match the jury's ground truth. Ask the organizers (§8). If they do not answer, follow the Roboflow COCO export of the test split (its `images[].id` by `file_name`, and its `categories[].id` by class name) and also ship `image_id_map.csv` (`file_name,image_id`).
3. Masks at native resolution (`retina_masks=True` in predict), RLE from `pycocotools.mask.encode(np.asfortranarray(mask.astype(np.uint8)))`, then `rle["counts"] = rle["counts"].decode("ascii")`.
4. Score threshold: write the JSON at `conf=0.001`, `max_det=100` (AP never drops when low-score detections are added, §2.6). The mIoU threshold is a separate value chosen on **val**.
5. Validate every file with `eval/check_submission.py`: loads with `COCO.loadRes`, every `image_id`/`category_id` exists in our GT, every RLE decodes to the right size, and `COCOeval(iouType="segm")` reproduces our number (± 0.5).
6. Submission schedule (max 5, the last counts): **#1 Sat ~00:30** baseline (format check — ask the organizers to confirm it parsed) · **#2 Sun 06:30** final student · **#3 Sun ≤ 11:30** only if a better (val-selected) model exists. Keep 2 spare. Never upload a worse file last.

### 6.3 Report (≤ 10 pages) — mirror the grading grid

Write it so the jury can tick each grading line. Page 1 starts with a **"Where to find each criterion"** table (criterion → section/figure/table).

| § | Content | Grid lines covered | Pages |
|---|---|---|---|
| 1 | Problem, SDG 14/15 context, contributions list (3 bullets) | P3 originality | 0.5 |
| 2 | Related work: drone litter datasets/models, foundation-model teachers, copy-paste/long tail, KD, edge | P3 originality (state of the art) | 0.8 |
| 3 | Data: stats, balancing before/after, split/leakage audit, mask QA, external data declared | P1 (5) | 1.2 |
| 4 | Method: baseline, teachers (SAM 2, DINOv2, OWLv2), student, why each fits drone images; pipeline figure | P2, P3 method + originality | 1.5 |
| 5 | Protocol: splits, epoch budget, seeds, metrics (COCO mask mAP, mIoU definition), hardware, versions | P3 rigor, P7 reproducibility | 0.6 |
| 6 | Results: P2 table, ablation, seeds (mean ± std, 95 % CI, Welch t-test), per-class AP, generalization, test results | P2, P3, P4 | 2.0 |
| 7 | Embedded: board declaration (exact model, RAM, model format), export, FPS, p50/p95, RAM, size, W, J/image, FPS/W, temperature/throttling, quantization loss, MACs/params, Pareto | P5 (30) | 1.5 |
| 8 | AI agent: workflow diagram, what it automates, logs | P6 | 0.5 |
| 9 | Simulated UAV mission: setup, parameters, results, video link | Bonus +10 | 0.5 |
| 10 | Limitations (leakage risk, single dataset, sim-to-real), ethics, licence (CC BY-NC 4.0), conclusion | P7 report | 0.4 |
| — | References | — | 0.5 |

Rules: every number in the report comes from a file in `results/`; mean ± std everywhere a seed exists; say "val" or "test" next to every metric; declare external data and teacher weights with links.

### 6.4 Pitch (5 minutes, with demo)

| Time | Slide / action | Speaker |
|---|---|---|
| 0:00–0:30 | Problem: litter on Tunisian beaches, drones, why on-board | M1 |
| 0:30–1:30 | Method in one picture: teachers (SAM 2, DINOv2, OWLv2) → nano student; why drone images need it | M1 |
| 1:30–2:30 | Results: ablation bar chart, gain vs baseline with seeds, generalization, vs published 87.0 benchmark | M2 |
| 2:30–3:30 | **Live demo**: Pi 5 segmenting test images, FPS + power meter visible on camera | M3 |
| 3:30–4:30 | Simulated mission video → litter map with counts per class | M3 |
| 4:30–5:00 | Pareto curve + AI agent + "what we would do next" + thanks | M3 |

Rehearse twice with a timer. Have the demo **video** ready in case the live demo fails. Print one A4 "results card" (P5 numbers + definitions) to hand to the jury.

### 6.5 Jury measurement slot (15 minutes) — runbook

**Bring:** Pi 5 + Active Cooler, official 27 W USB-C PSU, inline USB-C power meter (PD pass-through), HDMI cable/monitor **or** laptop SSH (Ethernet cable as backup to Wi-Fi), keyboard, spare SD card with the same image, printed results card, phone to film the meter.

| Minute | Step |
|---|---|
| 0–2 | Plug PSU → meter → Pi. Show the board model (`cat /proc/device-tree/model`), RAM (`free -h`), model format and size (`du -sh`). |
| 2–4 | Idle power: read the meter for 60 s with nothing running (`P_idle`). Start the temperature/clock logger. |
| 4–9 | `python bench_pi.py --model final_ncnn_model --imgsz 640 --n 300 --warmup 30` → prints FPS, p50, p95, peak RAM, model size; read the meter's average power during the run (`P_load`). |
| 9–11 | Compute and show J/image = `P_load / FPS`, FPS/W = `FPS / P_load` (script prints them when you type the meter value). |
| 11–13 | Show the soak-test plot (temperature + clock vs time, `get_throttled` = `0x0`), quantization loss table, MACs/params. |
| 13–15 | Live demo on 3 images with masks drawn; answer questions. |

Dry-run this exact sequence at **08:00** with the final model. If something changes after 08:30, it does not go on the board.

---

## 7. References

Keys are cited in the text as `[Key]`. Links as found on 5 Dec 2026.

- **[Andriolo2022BLFL]** Andriolo U., Garcia-Garin O., Vighi M., Borrell A., Gonçalves G. (2022). *Beached and Floating Litter Surveys by Unmanned Aerial Vehicles: Operational Analogies and Differences*. Remote Sensing 14(6):1336. 10.3390/rs14061336 · https://doi.org/10.3390/rs14061336
- **[Andriolo2023GSD]** Andriolo U., Topouzelis K., van Emmerik T., et al. (2023). *Drones for litter monitoring on coasts and rivers: suitable flight altitude and image resolution*. Marine Pollution Bulletin 195:115521. 10.1016/j.marpolbul.2023.115521 · https://edepot.wur.nl/639045
- **[Aouadi2025RoboflowV1]** Anas Aouadi (Roboflow workspace anas-aouadi-28tuc) (2025). *Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images, version 1 (Roboflow Universe, instance segmentation)*. Roboflow Universe. https://universe.roboflow.com/anas-aouadi-28tuc/tunisian-mediterranean-coastal-marine-litter-trash-dataset-drone-based-real-world-images/dataset/1
- **[Barz2020ciFAIR]** Bjorn Barz, Joachim Denzler (2020). *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*. Journal of Imaging 6(6):41. 10.3390/jimaging6060041 · https://arxiv.org/abs/1902.00423
- **[Cabreira2019CPP]** Cabreira T.M., Brisolara L.B., Ferreira P.R. Jr. (2019). *Survey on Coverage Path Planning with Unmanned Aerial Vehicles*. Drones 3(1):4. 10.3390/drones3010004 · https://doi.org/10.3390/drones3010004
- **[Choset2000BCD]** Choset H. (2000). *Coverage of Known Spaces: The Boustrophedon Cellular Decomposition*. Autonomous Robots 9(3):247-253. 10.1023/A:1008958800904 · https://doi.org/10.1023/A:1008958800904
- **[COCO-DetectionEval]** COCO Consortium (cocodataset.org) (n.d. (live page, accessed 2026-12-05)). *COCO Detection Evaluation*. COCO website. https://cocodataset.org/#detection-eval
- **[Cordts2016Cityscapes]** Marius Cordts et al. (2016). *The Cityscapes Dataset for Semantic Urban Scene Understanding*. CVPR 2016. arXiv:1604.01685 · https://www.cityscapes-dataset.com/benchmarks/
- **[Dvornik2018Context]** Nikita Dvornik, Julien Mairal, Cordelia Schmid (2018). *Modeling Visual Context is Key to Augmenting Object Detection Datasets*. ECCV 2018. arXiv:1807.07428 · https://arxiv.org/abs/1807.07428
- **[EspressifCocoDetect]** Espressif Systems (n.d. (component v0.4.1; accessed 2026-12-05)). *espressif/coco_detect component v0.4.1 README (ESP-DL YOLO11n)*. ESP Component Registry. https://components.espressif.com/components/espressif/coco_detect/versions/0.4.1/readme
- **[Everingham2010VOC]** Mark Everingham, Luc Van Gool, Christopher K. I. Williams, John Winn, Andrew Zisserman (2010). *The PASCAL Visual Object Classes (VOC) Challenge*. IJCV 88(2):303-338. 10.1007/s11263-009-0275-4 · https://doi.org/10.1007/s11263-009-0275-4
- **[Faber2024DINOv2FairMOT]** Niels G. Faber, Seyed Sahand Mohammadi Ziabari, Fatemeh Karimi Nejadasl (2024). *Leveraging Foundation Models via Knowledge Distillation in Multi-Object Tracking: Distilling DINOv2 Features to FairMOT*. arXiv (MSc thesis). arXiv:2407.18288 · https://arxiv.org/abs/2407.18288
- **[Figueiredo2024VideoLeak]** Ravi B. D. Figueiredo, Hugo A. Mendes (2024). *Analyzing Information Leakage on Video Object Detection Datasets by Splitting Images Into Clusters With High Spatiotemporal Correlation*. IEEE Access 2024. 10.1109/ACCESS.2024.3383047 · https://doi.org/10.1109/ACCESS.2024.3383047
- **[Fourret2025DINOv2YOLO]** Guillaume Fourret, Marc Chaumont, Christophe Fiorio, Gerard Subsol (the author-site PDF filename also lists Brau) (2025). *Improving YOLOv8 for Fast Few-Shot Object Detection by DINOv2 Distillation*. IEEE ICIP 2025. https://www.lirmm.fr/%7Echaumont/publications/ICIP-2025-FOURRET-CHAUMONT-FIORIO-SUBSOL-BRAU-DinoDistillationIntoYoloV8_ForFSD.pdf
- **[Ghiasi2021CopyPaste]** Golnaz Ghiasi et al. (2021). *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*. CVPR 2021 (oral). arXiv:2012.07177 · https://arxiv.org/abs/2012.07177
- **[Glazner2025FindLeak]** Noam Glazner, Noam Tsfaty, Sharon Shalev, Avishai Weizman (2025). *Find the Leak, Fix the Split: Cluster-Based Method to Prevent Leakage in Video-Derived Datasets*. arXiv (accepted to ICSEE 2026). arXiv:2511.13944 · https://arxiv.org/abs/2511.13944
- **[Gupta2019LVIS]** Agrim Gupta, Piotr Dollar, Ross Girshick (2019). *LVIS: A Dataset for Large Vocabulary Instance Segmentation*. CVPR 2019. arXiv:1908.03195 · https://arxiv.org/abs/1908.03195
- **[Hidaka2023BePLiv2]** Mitsuko Hidaka, Koshiro Murakami, Shintaro Kawahara, Daisuke Sugiyama, Yujin Nakagawa, Shin'ichiro Kako, Daisuke Matsuoka (2023). *BePLi Dataset v2: Beach Plastic Litter Dataset version 2*. SEANOE (companion paper Data in Brief 61:111867, 2025). 10.17882/96963 · https://seanoe.org/data/00858/96963
- **[Jacob2018IntegerQuant]** Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018, pp. 2704-2713. arXiv:1712.05877; doi:10.1109/CVPR.2018.00286 · https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html
- **[Ji2023SAMNotPerfect]** Wei Ji, Jingjing Li, Qi Bi (2023). *Segment Anything Is Not Always Perfect: An Investigation of SAM on Different Real-world Applications*. arXiv. arXiv:2304.05750 · https://arxiv.org/abs/2304.05750
- **[Jocher2026-pycocotools]** Glenn Jocher (2026). *pycocotools vs YOLO mAP: what Ultralytics 8.4.219 fixed*. Ultralytics blog (2026-11-26). https://www.ultralytics.com/blog/pycocotools-yolo-map
- **[Jocher2026YOLO26]** Glenn Jocher, Jing Qiu, Mengyu Liu, Shuai Lyu, Fatih Cagatay Akyon, Muhammet Esat Kalfaoglu (2026). *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*. arXiv preprint (2 Jun 2026). arXiv:2606.03748 · https://arxiv.org/abs/2606.03748
- **[Kirillov2023SAM]** Alexander Kirillov et al. (2023). *Segment Anything*. arXiv 2304.02643 (ICCV 2023; venue not shown on the arXiv page). arXiv:2304.02643 · https://arxiv.org/abs/2304.02643
- **[Kisantal2019SmallObjAug]** Mate Kisantal, Zbigniew Wojna, Jakub Murawski, Jacek Naruniec, Kyunghyun Cho (2019). *Augmentation for small object detection*. arXiv preprint. arXiv:1902.07296 · https://arxiv.org/abs/1902.07296
- **[Kraft2021UAVVaste]** Marek Kraft, Mateusz Piechocki, Bartosz Ptak, Krzysztof Walas (2021). *Autonomous, Onboard Vision-Based Trash and Litter Detection in Low Altitude Aerial Images Collected by an Unmanned Aerial Vehicle*. Remote Sensing 13(5):965. 10.3390/rs13050965 · https://www.mdpi.com/2072-4292/13/5/965
- **[Liao2025RTDETRv4]** Zijun Liao et al. (2025). *RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models*. arXiv preprint (community tracker lists ECCV 2026; not verified). arXiv:2510.25257 · https://arxiv.org/abs/2510.25257
- **[Lin-cocoapi]** Tsung-Yi Lin et al. (COCO API maintainers) (2014-2025 (pycocotools 2.0.11 released 2025-12-15)). *cocodataset/cocoapi - pycocotools (coco.py, cocoeval.py, mask.py, common/maskApi.c)*. GitHub / PyPI. https://github.com/cocodataset/cocoapi
- **[Lin2025SAMRefiner]** Yuqi Lin, Hengjia Li, Wenqi Shao, Zheng Yang, Jun Zhao, Xiaofei He, Ping Luo, Kaipeng Zhang (2025). *SAMRefiner: Taming Segment Anything Model for Universal Mask Refinement*. ICLR 2025. arXiv:2502.06756 · https://arxiv.org/abs/2502.06756
- **[Liu2026CoastalLitterNet]** Baozhan Liu, Yikai Huang, Kaihua Huang, Bingxin Liu, Cuiling Yin, Zhendong Li (2026). *A Lightweight Coastal Litter Segmentation Network with Feature Gating and Multiscale Context for UAV Imagery*. Remote Sensing 18(20):3541 (16 Oct 2026). 10.3390/rs18203541 · https://www.mdpi.com/2072-4292/18/20/3541
- **[Liu2026PLASNet]** Yongying Liu, Jiaqi Wang, Jian Song, Xinlei Shao, Yijia Chen, Nan Xu, Katsunori Mizuno, Shigeru Tabeta, Fan Zhao (2026). *PLAS-Net: Pixel-Level Area Segmentation for UAV-Based Beach Litter Monitoring*. arXiv (23 Apr 2026). arXiv:2604.21313 · https://arxiv.org/abs/2604.21313
- **[Martin2018UAV]** Martin C., Parkes S., Zhang Q., Zhang X., McCabe M.F., Duarte C.M. (2018). *Use of unmanned aerial vehicles for efficient beach litter monitoring*. Marine Pollution Bulletin 131:662-673. 10.1016/j.marpolbul.2018.04.045 · https://doi.org/10.1016/j.marpolbul.2018.04.045
- **[Minderer2023OWLv2]** Matthias Minderer, Alexey Gritsenko, Neil Houlsby (2023). *Scaling Open-Vocabulary Object Detection*. NeurIPS 2023 (spotlight). arXiv:2306.09683 · https://arxiv.org/abs/2306.09683
- **[Nagel2021QuantWhitePaper]** Markus Nagel, Marios Fournarakis, Rana Ali Amjad, Yelysei Bondarenko, Mart van Baalen, Tijmen Blankevoort (2021). *A White Paper on Neural Network Quantization*. arXiv preprint. arXiv:2106.08295 · https://arxiv.org/abs/2106.08295
- **[Oquab2023DINOv2]** Maxime Oquab, Timothee Darcet, Theo Moutakanni, et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. arXiv 2023 (v2 Feb 2024). arXiv:2304.07193 · https://arxiv.org/abs/2304.07193
- **[Pfeiffer2023Electronics]** Pfeiffer et al. (co-authors Valentino, D'Amico, Piroddi, Galone, Calleja, Farrugia, Colica) (2023). *Use of UAVs and Deep Learning for Beach Litter Monitoring*. Electronics 12(1):198. 10.3390/electronics12010198 · https://mdpi.com/2079-9292/12/1/198
- **[Pizzi2022SSCD]** Ed Pizzi, Sreya Dutta Roy, Sugosh Nagavara Ravindra, Priya Goyal, Matthijs Douze (2022). *A Self-Supervised Descriptor for Image Copy Detection*. CVPR 2022. arXiv:2202.10261 · https://github.com/facebookresearch/sscd-copy-detection
- **[Ranzinger2024AMRADIO]** Mike Ranzinger, Greg Heinrich, Jan Kautz, Pavlo Molchanov (2024). *AM-RADIO: Agglomerative Vision Foundation Model -- Reduce All Domains Into One*. CVPR 2024. arXiv:2312.06709 · https://arxiv.org/abs/2312.06709
- **[Ravi2024SAM2]** Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, et al. (2024). *SAM 2: Segment Anything in Images and Videos*. ICLR 2025 (proceedings.iclr.cc, oral); arXiv v1 2024-08-01. arXiv:2408.00714 · https://arxiv.org/abs/2408.00714
- **[Reddi2020MLPerfInference]** Vijay Janapa Reddi, Christine Cheng, David Kanter, et al. (2020). *MLPerf Inference Benchmark*. ISCA 2020. arXiv:1911.02549 · https://arxiv.org/abs/1911.02549
- **[Robicheaux2025RF100VL]** Peter Robicheaux, Matvei Popov, Anish Madan, et al. (2025). *Roboflow100-VL: A Multi-Domain Object Detection Benchmark for Vision-Language Models*. NeurIPS 2025 Datasets & Benchmarks. arXiv:2505.20612 · https://arxiv.org/abs/2505.20612
- **[Robinson2026RFDETR]** Isaac Robinson, Peter Robicheaux, Matvei Popov, Deva Ramanan, Neehar Peri (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. ICLR 2026. arXiv:2511.09554 · https://arxiv.org/abs/2511.09554
- **[RoboflowCOCOid0]** Roboflow community and staff (n.d.). *Managing category id=0 in COCO JSON export (Roboflow forum)*. Roboflow forum (accessed 2026-12-05). https://discuss.roboflow.com/t/managing-category-id-0-in-coco-json-export/6994
- **[RPiDocsVcgencmd]** Raspberry Pi Ltd (2026 (living documentation)). *Raspberry Pi OS documentation: vcgencmd*. Raspberry Pi Documentation. https://www.raspberrypi.com/documentation/computers/os.html
- **[RuizPonce2023POSEIDON]** Pablo Ruiz-Ponce, David Ortiz-Perez, Jose Garcia-Rodriguez, Benjamin Kiefer (2023). *POSEIDON: A Data Augmentation Tool for Small Object Detection Datasets in Maritime Environments*. Sensors 23(7):3691. 10.3390/s23073691 · https://pmc.ncbi.nlm.nih.gov/articles/PMC10099051/
- **[Seddik2026TUNMED]** Seddik H., Harrazi M., Chaouachi R.S., Ouerghie R., Zaaboub N., Aouadi A. (2026). *Tunisian Mediterranean Coastal Marine Litter (and trash) Dataset: Drone-Based Real-World Images for Detection, Classification and Segmentation (TUN-MED-MAR-UAV-LITTER) - Zenodo v1/v2 and Dataset Description PDF v1.0*. Zenodo. 10.5281/zenodo.21965497 (v1, 2026-08-16); 10.5281/zenodo.23624900 (v2, 2026-10-24, modified 2026-11-29) · https://zenodo.org/records/23624900
- **[Shrivastava2016OHEM]** Abhinav Shrivastava, Abhinav Gupta, Ross Girshick (2016). *Training Region-based Object Detectors with Online Hard Example Mining*. CVPR 2016 (oral). arXiv:1604.03540 · https://arxiv.org/abs/1604.03540
- **[Tran2026SAMSupervision]** Le-Anh Tran (2026). *Exploring SAM Supervision for Fine-Grained UAV Target Segmentation under Data Scarcity*. arXiv (4 Jul 2026). arXiv:2607.03754 · https://arxiv.org/abs/2607.03754
- **[Tschand2024MLPerfPower]** Arya Tschand et al. (2024 (v2 Feb 2025)). *MLPerf Power: Benchmarking the Energy Efficiency of Machine Learning Systems from Microwatts to Megawatts for Sustainable AI*. arXiv preprint (HPCA 2025 venue not confirmed). arXiv:2410.12032 · https://arxiv.org/abs/2410.12032
- **[UltralyticsClsPw2026]** ahmet-f-gumustas (contributor); Ultralytics (2026). *PR #23565: cls_pw class-imbalance weighting (released in Ultralytics v8.4.37)*. GitHub PR / release v8.4.37 (2026-04-10). https://github.com/ultralytics/ultralytics/pull/23565
- **[UltralyticsKD2026]** Ultralytics (2026). *Knowledge Distillation guide + DistillationModel API reference (ultralytics/nn/distill_model.py)*. Official Ultralytics documentation. https://docs.ultralytics.com/guides/knowledge-distillation
- **[UltralyticsRPi2026]** Ultralytics (2026 (benchmarks run with ultralytics 8.4.108; page undated)). *Quick Start Guide: Raspberry Pi with Ultralytics YOLO26 (benchmarks section)*. Ultralytics Docs. https://docs.ultralytics.com/guides/raspberry-pi/
- **[UltralyticsSegment2026]** Ultralytics (2026). *Instance Segmentation task docs (YOLO26-seg pretrained model table)*. Ultralytics Docs. https://docs.ultralytics.com/tasks/segment/
- **[Wang2024ZeroShotDebris]** Raymond Wang, Nicholas R. Record, D. Whitney King, Tahiya Chowdhury (2024). *Designing A Sustainable Marine Debris Clean-up Framework without Human Labels*. ACM SIGCAS/SIGCHI COMPASS 2024. arXiv:2405.14815 · https://arxiv.org/abs/2405.14815
- **[Zhao2023XPaste]** Zhao et al. (2023). *X-Paste: Revisiting Scalable Copy-Paste for Instance Segmentation using CLIP and StableDiffusion*. ICML 2023 (PMLR v202). arXiv:2212.03863 · https://arxiv.org/abs/2212.03863

---

## 8. Questions to ask the organizers (now)

1. Is the scored test set the Roboflow v1 `test` split (1,440 images), the Kaggle/Zenodo `test` split (179 images), or a hidden set given later? When?
2. Ground-truth conventions for the JSON: `image_id` mapping (can we get the test `images` list or a sample GT file?) and `category_id` (0–6 or 1–7)?
3. How is mIoU computed from our JSON (score threshold? background included?)
4. Latency definition for the scale: model inference only, or end-to-end (pre-process + inference + post-process)?
5. Are other teacher models acceptable (e.g. OWLv2, SAM 2.1, newer models), and does a Pi with an accelerator HAT still count as "single-board computer"?
6. Our Google Drive folder link and the slot time for the board measurement.

---

## Appendix A — Tested helper functions

Polygon rotations/flips that match `np.rot90`/flips (M1.4), repeat-factor sampling (M1.4), mIoU (M2.5), latency/energy (M3.4) and the Pareto filter (§2.7). `python snippets_test.py` prints five `OK` lines (re-run on 5 Dec 2026).

```python
"""Scratch tests for the helper snippets that go into the team plan (numpy + OpenCV only)."""
import math
import numpy as np
import cv2


# ---------- 1. Polygon transforms that match np.rot90 / flips (YOLO-normalised coords) ----------
def rot90_poly(xy: np.ndarray, k: int) -> np.ndarray:
    """xy: (N,2) normalised (x=col/W, y=row/H). Matches np.rot90(img, k) (counter-clockwise)."""
    out = xy.copy()
    for _ in range(k % 4):
        out = np.stack([out[:, 1], 1.0 - out[:, 0]], axis=1)
    return out


def flip_poly(xy: np.ndarray, horizontal: bool) -> np.ndarray:
    out = xy.copy()
    if horizontal:
        out[:, 0] = 1.0 - out[:, 0]
    else:
        out[:, 1] = 1.0 - out[:, 1]
    return out


def raster(xy: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    pts = np.round(xy * [w, h]).astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    return m


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_transforms():
    h, w = 1200, 2000  # non-square on purpose
    poly = np.array([[0.10, 0.20], [0.45, 0.15], [0.50, 0.60], [0.15, 0.70]])
    m = raster(poly, h, w)
    for k in range(4):
        rm = np.rot90(m, k)
        pm = raster(rot90_poly(poly, k), rm.shape[0], rm.shape[1])
        assert iou(rm.astype(bool), pm.astype(bool)) > 0.99, k
    assert iou(np.fliplr(m).astype(bool), raster(flip_poly(poly, True), h, w).astype(bool)) > 0.99
    assert iou(np.flipud(m).astype(bool), raster(flip_poly(poly, False), h, w).astype(bool)) > 0.99
    print("transforms OK")


# ---------- 2. Repeat-factor sampling (Gupta et al., LVIS 2019) ----------
def repeat_factors(image_classes: list[set[int]], t: float) -> np.ndarray:
    n = len(image_classes)
    freq = {}
    for cs in image_classes:
        for c in cs:
            freq[c] = freq.get(c, 0) + 1
    r_c = {c: max(1.0, math.sqrt(t / (k / n))) for c, k in freq.items()}
    return np.array([max([r_c[c] for c in cs], default=1.0) for cs in image_classes])


def stochastic_round(r: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.floor(r)
    return (base + (rng.random(len(r)) < (r - base))).astype(int)


def test_rfs():
    imgs = [{5}] * 80 + [{5, 6}] * 5 + [{6}] * 5 + [{4}] * 10  # plastic common, wood/other rare
    r = repeat_factors(imgs, t=0.3)
    assert r[0] == 1.0  # plastic-only images not repeated (f=0.85)
    assert abs(r[-1] - math.sqrt(0.3 / 0.10)) < 1e-9  # other: f=0.10
    reps = stochastic_round(r, 0)
    assert reps.min() >= 1
    print("rfs OK", r[-1].round(3), reps.sum())


# ---------- 3. mIoU from semantic rasterisation (0 = background, 1..C = classes) ----------
def confusion(gt: np.ndarray, pr: np.ndarray, ncls: int) -> np.ndarray:
    idx = gt.astype(np.int64) * ncls + pr.astype(np.int64)
    return np.bincount(idx.ravel(), minlength=ncls * ncls).reshape(ncls, ncls)


def miou_from_conf(cm: np.ndarray, skip_background: bool = True):
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1) - tp
    ious = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    sel = ious[1:] if skip_background else ious
    return float(np.nanmean(sel)), ious


def paint(instances, h, w):
    """instances: list of (class_id 1..C, score, bool mask). Highest score painted last (wins)."""
    sem = np.zeros((h, w), np.uint8)
    for c, s, m in sorted(instances, key=lambda t: t[1]):
        sem[m] = c
    return sem


def test_miou():
    h, w = 10, 10
    a = np.zeros((h, w), bool); a[0:5, 0:5] = True
    b = np.zeros((h, w), bool); b[0:5, 0:4] = True
    gt = paint([(1, 1.0, a)], h, w)
    pr = paint([(1, 0.9, b)], h, w)
    m, ious = miou_from_conf(confusion(gt, pr, 3), skip_background=True)
    assert abs(ious[1] - 20 / 25) < 1e-9 and np.isnan(ious[2])
    print("miou OK", m)


# ---------- 4. Latency, FPS and energy ----------
def latency_stats(ms: np.ndarray, wall_s: float, avg_w: float, idle_w: float):
    n = len(ms)
    fps = n / wall_s
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(ms.mean()),
        "fps": fps,
        "J_per_img": avg_w / fps,
        "J_per_img_net": (avg_w - idle_w) / fps,
        "fps_per_W": fps / avg_w,
    }


def test_latency():
    ms = np.array([100.0] * 95 + [200.0] * 5)
    s = latency_stats(ms, wall_s=ms.sum() / 1000, avg_w=8.0, idle_w=3.0)
    assert s["p50_ms"] == 100.0 and 100.0 <= s["p95_ms"] <= 200.0
    assert abs(s["J_per_img"] - 8.0 / s["fps"]) < 1e-12
    print("latency OK", {k: round(v, 3) for k, v in s.items()})


# ---------- 5. Pareto front: maximise acc, minimise latency and energy ----------
def pareto_mask(acc, lat, en):
    pts = np.stack([-np.asarray(acc), np.asarray(lat), np.asarray(en)], 1)  # all to minimise
    keep = np.ones(len(pts), bool)
    for i in range(len(pts)):
        dominated = np.all(pts <= pts[i], 1) & np.any(pts < pts[i], 1)
        keep[i] = not dominated.any()
    return keep


def test_pareto():
    acc = [0.80, 0.82, 0.78, 0.82]
    lat = [100, 150, 120, 140]
    en = [0.8, 1.0, 0.9, 1.0]
    k = pareto_mask(acc, lat, en)
    assert k.tolist() == [True, False, False, True], k
    print("pareto OK")


if __name__ == "__main__":
    test_transforms()
    test_rfs()
    test_miou()
    test_latency()
    test_pareto()
```

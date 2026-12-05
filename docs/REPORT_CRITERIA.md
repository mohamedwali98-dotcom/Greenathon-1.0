# Report Criteria — get it right the first time

Owner: Rayen (lead) · inputs from Ayoub (results) and Wali (embedded, sim, agent).
Goal: a report the jury can **score line by line in 5 minutes**, ≤ 10 pages, mostly figures and tables.

---

## 1. Hard rules (break one = lose points)

| # | Rule |
|---|---|
| R1 | **≤ 10 pages including references and appendices.** A4, one column, body text ≥ 10 pt, margins ≥ 2 cm. Count pages on the final PDF, not the draft |
| R2 | **Every grading line is answered** (§3 map). Page 1 carries a "Where to find each criterion" table |
| R3 | **Board declared exactly:** model, chip, RAM, runtime, precision, input size (e.g. `Redmi Note 14 Pro+ · Snapdragon 7s Gen 3 · 12 GB · TFLite FP16 GPU · 640×640`) |
| R4 | **Every number comes from a file** in `results/` or `results/`; say **val** or **test** next to every metric |
| R5 | **Seeds:** mean ± std (n = 3–5) wherever a seed exists; never a single cherry-picked run |
| R6 | **Declare** external data (UAVVaste…), teacher models and their public weights, dataset licence (CC BY-NC 4.0, Zenodo DOI) |
| R7 | **Limits section** exists (leakage risk, phone energy caveat, sim-to-real gap) |

## 2. Page budget (10 pages)

| Page | Section | Content (figure-first) | Grid lines |
|---|---|---|---|
| 1 | Title · abstract (5 lines) · criterion map · pipeline figure | 1 big pipeline diagram (teachers → student → phone) | all |
| 2 | Problem & related work | 1 positioning **table** (our work vs PLAS-Net, CoastalLitterNet, organizers' benchmark) | P3 originality |
| 3 | Data (P1) | class histogram **before/after** balancing · split/leakage audit table · mask-QC image grid | P1 (5) |
| 4 | Method (P2, P3) | method figure: SAM 2 + DINOv2 copy-paste examples, distillation diagram · **model-family comparison table** | P2, P3 method |
| 5–6 | Results (P3, P4) | ablation **bar chart** · seeds table (mean ± std, 95 % CI, p-value) · per-class AP chart · generalization table (G1/G2/G3) · 1 qualitative grid (success + failure cases) | P3, P4 |
| 7 | Embedded (P5) | **hardware comparison table** · P5 results table · thermal plot · quantization table · Pareto curve | P5 (30) |
| 8 | AI agent (P6) + simulated mission (bonus) | n8n workflow diagram · mission map with detections · density per class per zone | P6, +10 |
| 9 | Multi-architecture bonus · limits · conclusion | comparison table (same conditions) · 5-line limits list | +5, P7 |
| 10 | References | ≤ 25 entries, compact style | — |

**Text budget:** ≤ 40 % of each page is prose; no paragraph longer than 6 lines; one message per paragraph.

## 3. Grading-grid map (fill the "Where" column, put it on page 1)

| Criterion | Pts | Proof the jury looks for | Where |
|---|---|---|---|
| P1 stats + balancing before/after | 2 | Two histograms side by side, imbalance ratio | Fig. |
| P1 test never seen | 2 | Leakage audit table + rule used | Tab. |
| P1 mask quality check | 1 | Image grid + SAM 2 vs polygon IoU histogram | Fig. |
| P2 baseline from the 8 families, no FM | 3 | Baseline row, default hyper-params stated | Tab. |
| P2 justified network / size / hyper-params | 2 | Family comparison table + 3-line justification | Tab. |
| P3 FM method implemented | 6 | Method figure + teacher names/weights | Fig. |
| P3 mAP gain vs baseline | 6 | Ablation chart, Δ vs baseline | Fig. |
| P3 generalization | 4 | G1/G2/G3 table | Tab. |
| P3 ablation table | 5 | One row per contribution, Δ each | Tab. |
| P3 3–5 seeds, mean ± std | 4 | Seeds table + CI | Tab. |
| P3 originality vs state of the art | 5 | Positioning table + drone-specific reasoning | Tab. |
| P4 test mask mAP50-95 · mIoU | 7+3 | Final test numbers, mIoU definition | Tab. |
| P5 export · runs on board | 3+3 | Format + photo of the phone running | Fig. |
| P5 FPS · latency p50/p95 | 6+4 | Results table + level reached | Tab. |
| P5 RAM · size · energy · temperature | 3+5+2 | Table + meter photo + thermal plot | Tab./Fig. |
| P5 quantization loss · FLOPs/params | 2+2 | FP32/FP16/INT8 table | Tab. |
| P6 agent · auto metrics · Pareto | 4+3+3 | Workflow diagram + Pareto plot | Fig. |
| P7 reproducibility | 4 | Repo link, versions, seeds, one-command retrain | Text |
| Bonus multi-architecture · sim mission | +5 / +10 | Same-conditions table · mission figure | Tab./Fig. |

## 4. Required comparisons (the "why" behind each choice)

Each comparison = **one table + a 2-line verdict**. Rows are options, columns are the criteria the spec scores.

| Comparison | Options (rows) | Columns |
|---|---|---|
| **Hardware** | ESP32-S3 · Raspberry Pi 5 · Pi 5 + Hailo · Jetson Orin Nano · **phone** | category, can segment?, expected FPS @640, energy measurable with USB meter?, owned?, expected P5 → source: `docs/HARDWARE_SELECTION.md` |
| **Model family** | YOLO11n-seg · YOLO26n-seg · YOLOv12n-seg · RF-DETR SegNano · (YOLOv13 / RT-DETR / D-FINE excluded + why) | seg support, params, GFLOPs, COCO mask mAP, our val mAP, phone FPS |
| **Model size** | n vs s | mAP gain vs FPS / energy cost on the phone |
| **Teacher methods** | B · D1 · C2 · C3 · C1 · C4 | what it fixes in drone images, Δ mask mAP (mean ± std), inference cost (0) |
| **Export / precision** | FP32 `.pt` · TFLite FP16 · TFLite INT8 | size MB, latency, mask mAP, Δ vs FP32 |
| **Delegate** | phone CPU (4 threads) · GPU | p50/p95, FPS, W |
| **Simulation option** | test-image flyover · Blender · SITL · Gazebo | realism, setup time, chosen tier |

## 5. Figure and table quality

- Every figure has a **self-contained caption** (what, which split, n seeds, the takeaway in one sentence).
- Axis labels with units; same colour per method in every chart; colour-blind-safe palette; readable when printed in grey.
- Tables: best value **bold**, ± std in the same cell, units in the header, ≤ 8 rows.
- Images: qualitative grids show **both successes and failures** (jury credits honesty), with class colours matching the legend.
- Resolution ≥ 200 dpi; no screenshots of terminals except the meter/phone photo.
- Number every figure/table and reference it in the text.

## 6. Writing quality

- Lead each section with its **result** in one sentence, then the evidence.
- Short sentences, active voice, consistent terms (pick "student", "teacher", "mask mAP50-95" and never switch).
- Units everywhere (ms, FPS, W, J/image, MB, °C, GFLOPs).
- No claims without a number or a citation; cite with [n].
- English or French, one language only, spell-checked.

## 7. Extra criteria a jury rewards

| Criterion | How to show it |
|---|---|
| **Honesty / rigor** | Negative results kept in the ablation; leakage-free subset reported next to the official test |
| **Statistical significance** | 95 % CI + Welch t-test p-value for the main gain |
| **Real-world relevance** | Litter density per class per zone; altitude and GSD; SDG 14/15 link (§7b) |
| **Efficiency trade-off** | One Pareto figure (accuracy vs latency vs energy) with the chosen point marked |
| **Reproducibility** | Repo URL, commit hash, `requirements.txt`, seeds, single retrain command |
| **Error analysis** | Per-class AP + confusion matrix + 4 failure images with a one-line cause each |
| **Consistency with the pitch** | Same figures in the slides; the demo shows the numbers from the table |


## 7b. ODD / SDG 14 and 15 — the impact story

The dataset itself is labelled **SDG (ODD) 14 – Life Below Water · SDG (ODD) 15 – Life on Land**. Show the jury that our system serves both, with numbers, not slogans.

| | SDG 14 — Life Below Water | SDG 15 — Life on Land |
|---|---|---|
| UN target | **14.1**: prevent and significantly reduce marine pollution of all kinds, in particular from land-based activities, including marine debris | **15.1 / 15.5**: conserve coastal and terrestrial ecosystems; reduce the degradation of natural habitats and halt biodiversity loss |
| UN indicator we feed | **14.1.1(b) plastic debris density** | Habitat condition of beach and dune systems (litter per zone over time) |
| What our system gives | Litter **density per class per zone** (items/100 m²) from the simulated survey; Plastic share; hot-spot map | Litter on dunes, rocks and Posidonia banks detected without people walking on fragile dunes; repeatable drone surveys |
| Why on-board / low energy matters | A phone/edge model runs during the flight, no upload of every image → long coastlines surveyed by small drones | Low J/image → more area per battery → more frequent monitoring |
| Where in the report | Page 1 abstract (1 line) + page 8 mission figure (density map) | Page 2 problem (1 line) + page 9 conclusion |

Rules:
- Put the **SDG 14 and 15 icons** (official UN colours) next to the title on page 1; no more than 2 lines of text about them on page 1.
- Tie each claim to a figure: density map (SDG 14.1.1b), J/m² and area per battery (efficiency), detections on dunes/rocks (SDG 15).
- In the pitch: one slide, "From a drone photo to SDG indicator 14.1.1(b)".

---

## 8. Final checklist (run 11:00, before export)

- [ ] PDF ≤ 10 pages (check the page count in the PDF viewer)
- [ ] Page-1 criterion map filled, every "Where" points to a real figure/table
- [ ] Board declaration line present (R3)
- [ ] Every metric tagged val/test, seeds as mean ± std
- [ ] Hardware and model comparison tables present with verdicts
- [ ] External data, teacher weights and licence declared
- [ ] Limits section present
- [ ] SDG 14 and 15 icons on page 1 and the density map tied to indicator 14.1.1(b)
- [ ] All figures numbered, captioned, referenced; fonts readable at 100 % zoom
- [ ] Numbers in report = numbers in `results/` / `results/` = numbers in the slides
- [ ] File name `NomEquipe_report.pdf`, opened once from the zip to check it renders

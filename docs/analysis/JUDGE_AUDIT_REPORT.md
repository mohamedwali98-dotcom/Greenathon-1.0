# Principal Judge Audit: `WINNING_PLAN.md` vs. `GREENATHON_MASTER_PLAN.md`

**Audit Scope:** Head-to-head review of `WINNING_PLAN.md`, `HARDWARE_SELECTION.md`, `docs/superpowers/plans/2026-12-05-phone-embedded.md`, `docs/superpowers/specs/2026-12-05-esp32s3-onboard-seg-design.md`, existing `Cad/` assets, and `GREENATHON_MASTER_PLAN.md` (`CoFoSeg-Guard`) against the official **115-point GREENATHON 1.0 (Challenge 2 — Coastal-FoundationSeg)** rubric and the ENSIT RIFTSI `TUN-MED-MAR-UAV-LITTER` v1.0 dossier.

---

## 1. Executive Scorecard Across the 10 Critical Dimensions

| # | Critical Dimension | `WINNING_PLAN.md` (+ `phone-embedded.md`) | `GREENATHON_MASTER_PLAN.md` (`CoFoSeg-Guard`) | Judge Winner & Why |
|---|---|:---:|:---:|---|
| **1** | **Dataset Split & ID Trap (P1 / P4)** | **10 / 10** | 7 / 10 | **`WINNING_PLAN`** — Caught the huge split mismatch: **Roboflow v1** (`9,539` imgs: `7624/475/1440`, `category_id=1..7`, `"Cardboar"` typo) vs. **Kaggle/Zenodo** (`10,397` imgs: `9667/551/179`, `0..6`), plus video-tile `-Copie` leakage. |
| **2** | **SAM 2 Usage & Balancing (P1 / P3)** | **9.5 / 10** | 8 / 10 | **`WINNING_PLAN`** — Crucial catch: wholesale replacing human polygons with SAM 2 masks can *lower* IoU against polygon test GT. Using SAM 2 as a **quality filter (`IoU ≥ 0.6`)** + **DINOv2-context Copy-Paste** (sand-on-sand, *Posidonia*-on-*Posidonia*) is safer and stronger. |
| **3** | **High-IoU Polytrash Mask Fix (P3 / P4)** | 6 / 10 | **10 / 10** | **`MASTER_PLAN`** — Caught why `mAP50=99.3%` drops to `mAP50-95=87.0%`: Ultralytics defaults (`mask_ratio=4`, `overlap_mask=True`) downsample mask loss to `160×160` and clip overlapping Polytrash. `mask_ratio=2, overlap_mask=False` fixes this at **0 inference FLOPs**. |
| **4** | **DINOv2 Distillation Method (P3)** | 7.5 / 10 | **9.5 / 10** | **`MASTER_PLAN`** — `WINNING_PLAN` relies on LightlyTrain pre-stage distillation (risks catastrophic forgetting during fine-tuning + v0.15 defaults to disallowed DINOv3). `MASTER_PLAN`'s **Offline Cached DINOv2 + Joint CWD/Cosine Distillation** trains jointly with zero external package traps. |
| **5** | **ENSIT Jury Alignment & 3-in-1 Story** | 8 / 10 | **10 / 10** | **`MASTER_PLAN`** — Explicitly cites all 3 of the ENSIT Jury's own 2025–2026 papers (`Harrazi & Seddik IEEE 2026`, `Chaouachi 2026`, `Aouadi & Seddik 2025`), addresses ENSIT's Page 9 ViT collapse (`74.1%`), and weaves Challenges 1 & 3 into named features. |
| **6** | **COCO Eval & JSON Precision (P4)** | **10 / 10** | 8.5 / 10 | **`WINNING_PLAN`** — Caught `conf=0.001, max_det=100, retina_masks=True` for COCO JSON (`+0.5–1.5 mAP` free vs. `conf=0.05`) while using a separate val-tuned threshold for `mIoU`, and noted Ultralytics' 1/4-res console mAP discrepancy vs. `pycocotools`. |
| **7** | **Embedded Hardware & P5 Protocol (30 pts)** | **9 / 10** *(via `phone-embedded.md`)* | **9 / 10** | **TIE (Merge Both)** — `phone-embedded.md` caught Ultralytics 8.4 `quantize=16/8`, GPU delegate fallback check, 10-min soak, and true per-frame `p50/p95`. `MASTER_PLAN` caught the **5V/2A non-fast-charge cable rule** (blocks 120W HyperCharge noise) + live HUD app. |
| **8** | **Compute & 30 GB Bandwidth Realism** | 7.5 / 10 | **9.5 / 10** | **`MASTER_PLAN`** — Uses **Colab Pro (L4/A100)** + local RTX 4050/3050 while protecting the **30 GB internet cap**. *(Adding `WINNING_PLAN`'s Kaggle 2×T4 on top gives 3–4 cloud GPUs in parallel!)* |
| **9** | **P6 AI Agent (`n8n` + Pareto — 10 pts)** | 8.5 / 10 | **9.5 / 10** | **`MASTER_PLAN`** — Uses a real FastAPI bridge + **Gemini Scientific Advisor node** inside n8n + automated LaTeX/Pareto builder, avoiding `WINNING_PLAN`'s reliance on `Execute Command` (disabled by default in recent n8n builds). |
| **10** | **Bonus +10 UAV Sim & Repo CAD Synergy** | **9 / 10** | **9 / 10** | **MASSIVE SYNERGY** — Combining the repo's existing **`beach_trash_sim_large.blend` + SolidWorks CFD/Shock tests** (`WINNING_PLAN` Tier 2) with `MASTER_PLAN`'s interactive **16-GCP Mahdia `CoastalTwin-UAV` + TSP cleanup router** is an unbeatable **10/10**. |

---

## 2. Critical Traps & Contradictions Exposed by This Audit

### Trap A — Stale Raspberry Pi 5 & ESP32-S3 Ghosts in Repo Docs
- **Issue:** Sections §2.2, §3.2, §5 (`M3.1–M3.9`), and §6.5 of `WINNING_PLAN.md` still instruct M3 (Wali) to set up a **Raspberry Pi 5 (`bench_pi.py`, `vcgencmd`, cooler, spare SD)**, and `2026-12-05-esp32s3-onboard-seg-design.md` proposes an **ESP32-S3 pico student** (which would tank P4 test mAP, forfeit up to 6 pts on P3 gain, and score Level 3–4 FPS).
- **Judge Ruling:** **Archive ESP32-S3 and Pi 5 completely.** Lock 100% onto **Redmi Note 14 Pro+** (`HARDWARE_SELECTION.md` + `phone-embedded.md` + `MASTER_PLAN`).

### Trap B — Which Test Split Does the Jury Actually Score? (`1,440` vs. `179` images)
- **Issue:** `GREENATHON_MASTER_PLAN.md` assumed the Kaggle/Zenodo `179`-image test split (`0..6` class IDs). If the jury evaluates against **Roboflow v1's COCO export** (`1,440` images, `category_id = 1..7` because Roboflow reserves `0` for the super-category), submitting `0..6` IDs scores **0.0 mAP**.
- **Judge Ruling:** Confirm `WINNING_PLAN.md` **§8 Questions 1–4 immediately** with the organizers, default to **Roboflow v1** (the URL in §3 of the spec PDF), remap `image_id` and `category_id` directly from Roboflow's `_annotations.coco.json`, and make **Submission #1** strictly a format-verification check with the jury.

### Trap C — Wholesale SAM 2 Polygon Replacement vs. Quality-Gated Audit
- **Issue:** Replacing every GT polygon where `IoU(SAM2, GT) ≥ 0.65` with SAM 2's pixel contour shifts training labels away from the human polygon convention used in the test set (and SAM 2 degrades on transparent plastic/broken glass).
- **Judge Ruling:** Follow `WINNING_PLAN.md` `M1.5 + M1.6`: **keep the original human polygons**, use SAM 2.1 to **(1)** generate the P1 Mask QA histogram & fix only obvious broken labels (`IoU < 0.3` inspected visually), and **(2)** filter clean cutouts for **DINOv2-context-matched Copy-Paste**. Capture high-IoU sharpness safely via `MASTER_PLAN`'s **`mask_ratio=2, overlap_mask=False`**.

### Trap D — Empirical `p50 / p95` Latency on Redmi Note 14 Pro+
- **Issue:** Standard TFLite `benchmark_model` summary output prints `avg` and `std` (not true empirical `p50`/`p95` across frames), and excludes mask post-processing.
- **Judge Ruling:** Follow `phone-embedded.md` Task 2 + `WINNING_PLAN` §2.2: log **true per-frame empirical timings** over 300 real 640×640 images and report **both** pure model inference (`benchmark_model` GPU delegate, verifying no silent CPU fallback) and end-to-end latency, plus a **10-minute thermal soak** and **idle-vs-load delta Watts** at **100% battery** over a **5V/2A non-fast-charge cable**.

### Trap E — Honest P3 Gain Expectations (`87.0%` Ceiling vs. Generalization Sets)
- **Reality Check:** On a near-saturated split (`87.0%` baseline), gaining `≥ +5.0` mAP is mathematically tight unless the organizers' unseen test set comes from harder/unseen zones.
- **Judge Ruling:** Never artificially weaken the P2 baseline (`YOLO11n-seg`, default hyperparams, 3 seeds). Maximize genuine gain via **FM-CopyPaste + `mask_ratio=2, overlap_mask=False` + Joint DINOv2 CWD Distillation + Posidonia Hard-Negatives**, AND guarantee full marks on the remaining **24/30 P3 points** by reporting **3 Generalization Sets**:
  - **G1:** Official test split
  - **G2 (`test_clean`):** Official test purged of video-tile near-duplicates (`pHash > 10` & DINOv2 cosine `< 0.95`) — *where Foundation distillation shows the largest real gains*
  - **G3:** Declared external coastal/drone dataset (**UAVVaste** 3 GB drone masks AND/OR **BePLi v2** 200-img coastal masks, cloud-downloaded on Colab = 0 MB local cap).

---

## 3. The 10-Point "Perfect Plan" Synthesis (Recommended Final Alignment)

Merge these exact elements from both plans to eliminate every weakness:

1. **Clear Role Ownership:**
   - **Rayen (M1 — Colab Pro L4/A100):** Roboflow v1 download + video-leakage audit (`G2 test_clean`) + Repeat-Factor & **DINOv2-Context Copy-Paste** balancing + SAM 2.1 QA audit + Posidonia/OWLv2 hard negatives + Report lead.
   - **Ayoub (M2 — Colab Pro + Kaggle 2×T4 + RTX 3050):** Unified `run_exp.py` + **Joint DINOv2 CWD Distillation** + `mask_ratio=2, overlap_mask=False` + 3–5 seeds (`YOLO11n-seg`, `YOLO26n-seg`, + `YOLOv12n-seg` & `RF-DETR-Seg-Nano` bonus) + strict `pycocotools` (`conf=0.001, retina_masks=True`) + FastAPI/n8n Gemini AutoML agent.
   - **Wali (M3 — RTX 4050 + Redmi Note 14 Pro+):** TFLite FP16/INT8 + ONNX + NCNN export (`quantize=16/8`), true empirical per-frame `p50/p95` + 10-min thermal soak + 100%-battery 5V/2A idle-vs-load USB wattmeter benchmark, PLUS **Mahdia `CoastalTwin-UAV` fed by `beach_trash_sim_large.blend` + SolidWorks CAD/CFD showcase**.
2. **Page-1 Report Secret Weapon (`WINNING_PLAN` §6.3):** Put a **"Where to Find Each Criterion" Rubric Mapping Table on Page 1** pointing the jury directly to the exact Section, Table, and Figure for all 115 points, and cite ENSIT RIFTSI's 3 recent papers (`Seddik 2026`, `Harrazi & Seddik 2026`, `Chaouachi 2026`, `Aouadi & Seddik 2025`) alongside the 2024–2026 SOTA references.
3. **Hard Freezes (`WINNING_PLAN` §0):**
   - **Sat ~23:30:** Sub #1 uploaded (format check on Drive) + Redmi Note 14 Pro+ timing pipeline verified.
   - **Sun 06:30:** Final student checkpoint frozen (selected strictly on **`val`**, never `test`) → Sub #2 uploaded.
   - **Sun 08:30:** Redmi Note 14 Pro+ frozen at 100% battery with printed 1-page A4 Jury Results Card ready for the 09:00–12:00 slot.

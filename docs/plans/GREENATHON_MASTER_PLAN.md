# GREENATHON 1.0 — Master Championship Plan: **CoFoSeg-Guard**
**Challenge:** Challenge 2 — *Coastal-FoundationSeg* (100 Base + 15 Bonus = **115/115 Max**)  
**Core Mission:** Scientifically **surpass ENSIT RIFTSI Lab's published `87.0%` mask mAP@0.5:0.95 SOTA** on `TUN-MED-MAR-UAV-LITTER` while unifying **Challenge 1 (*SmallTrash-Net*)** and **Challenge 3 (*PosidoniaGuard*)** inside an edge-ready model deployed live on **Redmi Note 14 Pro+**.

---

## 1. Forensic Analysis of ENSIT RIFTSI's Published Benchmarks (Our Exact Targets to Beat)

From the official ENSIT RIFTSI dossier (*TUN-MED-MAR-UAV-LITTER v1.0, Oct 2026*, DOI: `10.5281/zenodo.21965497`), here are the **exact published numbers and explicitly stated limitations** we systematically solve and cite:

### 1.1 Published Instance Segmentation Baselines (640×640, 300 epochs, single `seed=0`, 179 test imgs / 360 instances)
| ENSIT Model | Box mAP50 | Box mAP50-95 | Mask mAP50 | **Mask mAP50-95** | T4 FP32 Speed |
|---|---:|---:|---:|---:|---|
| `YOLOv8n-seg` | 98.9 | 93.8 | 98.8 | **85.9%** | 14.0 ms / 71 FPS |
| **`YOLO11n-seg` (ENSIT SOTA)** | **99.3** | **95.0** | **99.3** | **87.0%** | 17.0 ms / 59 FPS |
| `YOLO26n-seg` | 98.6 | 91.7 | 98.6 | **84.6%** | 18.9 ms / 53 FPS |

### 1.2 The 5 Hidden Bottlenecks in ENSIT's Results (How We Beat 87.0%)
| Class (`ID`) | Test Inst. | `YOLO11n-seg` | `YOLO26n-seg` | Forensic Diagnosis & Our Targeted Fix |
|---|---:|---:|---:|---|
| `0: Cardboard` | 28 | 92.4 | 91.1 | Strong baseline; preserve via balanced sampling |
| `1: Fabrics` | 35 | **87.0** | **83.1** | High texture variance → **DINOv2 dense feature distillation** |
| `2: Glass` | 27 | 91.2 | 91.2 | Translucent/small shards → **SAM 2.1 boundary refinement** |
| `3: Metal` | 28 | 88.4 | 88.6 | Specular glare on sand → **DINOv2 illumination invariance** |
| **`4: Other`** *(Ropes, misc)* | **37** | **78.8 🚨** | **74.1 🚨** | **#1 Bottleneck (-13 pts vs Cardboard):** Extreme intra-class heterogeneity + thin ropes → **DINOv2 semantics + SAM 2.1 thin-mask refinement + targeted Copy-Paste** |
| `5: Plastic` | **186 (51.7%)** | 86.2 | 84.9 | Massive majority dominance + tiny caps/translucent bags → **Mandatory balancing + P2/STAL small-target focus** |
| **`6: Wood`** *(boxes, trunks)* | **19 (5.3%)** | **85.0 🚨** | **79.2 🚨** | **#2 Bottleneck (rarest class):** Confused with dried *Posidonia* & sand → **Hard-class Copy-Paste + PosidoniaGuard Hard-Negative Mining** |
| **ALL** | **360** | **87.0%** | **84.6%** | **Target: Beat 87.0% → 89.5–92%+ AND ≥ +5 mAP over our P2 baseline on the unseen hackathon test set!** |

**Five Published ENSIT Gaps Directly Addressed by `CoFoSeg-Guard`:**
1. **High-IoU Mask Collapse (`mAP@0.5 = 99.3%` vs `mAP@0.5:0.95 = 87.0%`):** Nearly **12.3–14.0 full mAP points** are lost strictly between IoU `0.50` and `0.95`. Standard YOLO-seg defaults to `mask_ratio=4` (160×160 prototype supervision) and `overlap_mask=True` (clips overlapping "Polytrash" instances). Setting **`overlap_mask=False` + `mask_ratio=2` (320×320 mask supervision) + SAM 2.1 polygon refinement** directly sharpens high-IoU mask precision at **ZERO extra inference FLOPs**.
2. **Why `YOLO26n-seg` (84.6%) trailed `YOLO11n-seg` (87.0%) by -2.4 pts:** YOLO26's NMS-free One-to-One (O2O) head receives sparser positive supervision on dense "Polytrash" and scarce classes (`Other`: 74.1, `Wood`: 79.2). Injecting **dense spatial supervision from DINOv2 ViT-B/14 (CWD Distillation)** resolves O2O supervision sparsity while keeping NMS-free edge latency.
3. **ViT Collapse on Imbalanced Coastal Data (Page 9):** ENSIT found standard ViTs averaged `74.1%` vs `82.6%` for CNNs (*"attention-based models struggle with class imbalance and small objects"*). We test and prove that **Foundation-pretrained Transformers (`RF-DETR-Seg-Nano`, DINOv2 backbone, ICLR 2026) and DINOv2→CNN distillation** eliminate the ViT small-object/imbalance penalty.
4. **Low Recall on Small & Overlapping Objects (Page 11):** ENSIT explicitly noted detection recall (`74.4–76.5%`) lags precision (`80.9–83.8%`) and recommended tiling, higher-resolution features, and multi-seed validation—which we directly implement via **Challenge 1 (*SmallTrash-Net*)** synergy (SAHI-tiled SAM 2.1 recovery + P2 stride-4 + Tiny Copy-Paste) and **3–5 seeds (`mean ± std` + paired statistical tests)**.
5. **Environmental Output Gap vs. Martin et al. (Page 7) & MobileNetV3-YOLO26 Continuity (Page 17):** We cite all three RIFTSI papers (Chaouachi et al. 2026, Aouadi & Seddik IEEE ASYU 2025, Harrazi & Seddik IEEE 2026) and deliver full **pixel-calibrated surface area ($cm^2$), litter density ($items/100 m^2$), plastic stock, and *Posidonia* entanglement metrics** over ENSIT's **real 16 Mahdia GCPs** in `CoastalTwin-UAV`.

---

## 2. Unified 3-in-1 System Architecture (`CoFoSeg-Guard`)

```mermaid
flowchart TB
    subgraph P1["P1: Leak-Free Mandatory Balancing (base1/Roboflow + Unseen Test Isolation)"]
        RAW["TUN-MED-MAR-UAV-LITTER<br/>7 Global Classes (IDs 0–6)"] --> PHASH["MD5 + pHash Leak Audit<br/>(0% Overlap with Unseen Test)"]
        PHASH --> BAL["Class-Targeted Balancing<br/>Boost Wood (5.3%), Other, Fabrics, Glass, Metal<br/>via SAM 2.1 Alpha Copy-Paste + Oversampling"]
    end

    subgraph P3["P3: Offline Foundation Teacher Ensemble (Colab Pro L4/A100)"]
        BAL --> SAM2["SAM 2.1 + Tiled SAHI<br/>IoU-Gated (>=0.65) Mask Sharpening<br/>& Tiny Debris Cutout Bank (Ch. 1)"]
        BAL --> GDINO["Grounding DINO + SAM 2<br/>Zero-Shot Posidonia oceanica Mining<br/>Hard-Negative Background Masks (Ch. 3)"]
        BAL --> DINO["DINOv2 ViT-B/14<br/>Offline Dense Patch Feature Cache<br/>(Solves Other/Wood/Fabrics Semantics)"]
    end

    subgraph TRAIN["P2 / P3 / +5 Bonus: Dual-Track Student Distillation & 4-Family Benchmark"]
        SAM2 & GDINO & DINO --> STUDENT["CoFoSeg-Guard Student<br/>YOLO26n/s-seg (NMS-Free, STAL, P2) & YOLO11n-seg<br/>+ mask_ratio=2, overlap_mask=False<br/>+ DINOv2 CWD/Cosine Loss + Posidonia Suppression"]
        BAL --> BENCH["Standardized 4-Family Benchmark (+5 Bonus)<br/>1. YOLO11n-seg (CNN) | 2. YOLO26n-seg (NMS-Free)<br/>3. YOLOv12n-seg (Area Attn) | 4. RF-DETR-Seg (DINOv2)"]
    end

    subgraph P6["P6: Real n8n Scientific AutoML Agent (10 pts)"]
        N8N["n8n Workflow + Gemini Advisor"] <--> STUDENT
        N8N --> ARTIFACTS["Auto Ablation Table (mean±std)<br/>+ 3D Accuracy–Latency–Energy Pareto Curve"]
    end

    subgraph EDGE["P5 (30 pts) & +10 Bonus: Redmi Note 14 Pro+ & Mahdia UAV Digital Twin"]
        STUDENT --> EXP["Export: .pt, .onnx, .tflite (FP16/INT8), .ncnn"]
        EXP --> PHONE["Redmi Note 14 Pro+ (Snapdragon 7s Gen 3)<br/>640x640 Local App + ADB Bench<br/>Target: 20-45 FPS, p95 <55ms, USB Wattmeter, 3-min °C"]
        EXP --> UAV["CoastalTwin-UAV: Real Mahdia GCPs (+10 Bonus)<br/>Chebba / Rejiche / Ghdhabna / Mahdia Tourist Zone<br/>3-7m & 15-25m (50% Overlap) + Litter & Posidonia Map"]
    end
```

---

## 3. Compute & Bandwidth Strategy (30 GB Data Cap Safe)

| Node | Hardware | Exact Role | Bandwidth Impact |
|---|---|---|---|
| **Google Colab Pro** *(Gemini Pro)* | **NVIDIA L4 (24 GB) or A100 (40 GB)** | • Direct cloud download of `TUN-MED-MAR-UAV-LITTER` (Kaggle/HF/Roboflow) + 200-img `BePLi v2` subset<br>• Offline **SAM 2.1 + Grounding DINO + DINOv2 ViT-B/14** feature caching<br>• Training **RF-DETR-Seg-Nano**, **YOLOv12n-seg**, ablations **E0–E8**, and **3–5 seeds** (`42, 123, 2026`, `7, 99`)<br>• Save every checkpoint & JSON straight to Google Drive | **0 MB** of local 30 GB quota (cloud-to-cloud) |
| **Laptop A** *(Teammates 1 & 2)* | **RTX 4050 (6 GB)** | • Local baseline sanity checks & `.pt → .onnx → .tflite (FP16/INT8) → .ncnn` export + calibration<br>• **Redmi Note 14 Pro+** ADB benchmark + live Android HUD app<br>• **`CoastalTwin-UAV`** interactive Mahdia mission simulator | ~1.5 GB one-time local dataset download (shared via USB) |
| **Laptop B** *(Teammate 3)* | **RTX 3050 (6 GB)** | • Local **n8n AutoML Scientific Agent** + FastAPI tracker<br>• Automated Pareto frontier, statistical t-test/Wilcoxon, & LaTeX ablation builder<br>• **≤10-page IEEE/CVPR PDF Report** + **5-min Pitch Deck** | Minimal (<200 MB) |
| **Edge Device** | **Redmi Note 14 Pro+** *(Snapdragon 7s Gen 3)* | Live local `640×640` inference for Sunday 09:00–12:00 jury evaluation (Smartphone tier: **Level 1 = ≥10 FPS, Max Latency = p95 <150 ms**) | 0 MB (100% offline local execution) |

---

## 4. Scientific Formulation & Planned Ablation Matrix

### 4.1 Mathematical Formulation of `CoFoSeg-Guard`
1. **Quality-Gated SAM 2.1 Mask Sharpening (P3 + Ch. 1):**
   $$M^* = \begin{cases} M_{\text{SAM2}} & \text{if } \operatorname{IoU}(M_{\text{GT}}, M_{\text{SAM2}}) \ge 0.65 \\ M_{\text{GT}} & \text{otherwise} \end{cases}$$
2. **Zero-Overhead DINOv2 Channel-Wise Feature Distillation (P3 Core):**
   Frozen `DINOv2 ViT-B/14` dense spatial maps $F_T \in \mathbb{R}^{C_T \times H \times W}$ are pre-cached offline on Colab. A training-only $1\times 1$ projector $P_\theta$ aligns student P3/P4 features $F_S$ to $F_T$ via Channel-Wise Knowledge Distillation (Shu et al., ICCV 2021) + cosine alignment (**discarded at export → 0 extra edge FLOPs**).
3. **PosidoniaGuard Hard-Negative Background Suppression (P3 + Ch. 3):**
   Grounding DINO + SAM 2 mine unlabeled *Posidonia oceanica* masks $M_{\text{Pos}} \leftarrow M_{\text{Pos}} \setminus \bigcup M_{\text{GT}}$. Pure-*Posidonia* hard-negative tiles are injected and false foreground activations inside $M_{\text{Pos}}$ incur an amplified background penalty $\beta_{\text{Pos}} = 2.0$:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{box/cls}} + \mathcal{L}_{\text{seg}}^{\text{hi-res}}(\text{ratio}=2) + \lambda_{\text{CWD}} \mathcal{L}_{\text{CWD}}\!\big(\phi(P_\theta(F_S)), \phi(F_T)\big) + \lambda_{\text{cos}}\!\big(1 - \cos(P_\theta(F_S), F_T)\big) + \lambda_{\text{Pos}} \mathcal{L}_{\text{FP-Pos}}(M_{\text{Pos}})$$

### 4.2 Complete Ablation & Multi-Architecture Matrix (P2 + P3 + +5 Bonus)
| ID | Model Family (Spec Book #) | Balanced | Hi-Res Mask (`r=2, ov=F`) | SAM 2.1 + Tiny Copy-Paste (Ch.1) | DINOv2 CWD Distill (Ch.2) | PosidoniaGuard Hard-Neg (Ch.3) | Purpose / Rubric Credit |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| **E0** | `YOLO11n-seg` *(Family 1)* | ✓ | — | — | — | — | **P2 Baseline** + Direct comparison vs ENSIT `87.0%` |
| **E1** | `YOLO26n-seg` *(Family 2)* | ✓ | — | — | — | — | **Family 2 Baseline** vs ENSIT `84.6%` |
| **E2** | `YOLOv12n-seg` *(Family 3)* | ✓ | — | — | — | — | **+5 Bonus** (Area Attention) |
| **E3** | `RF-DETR-Seg-Nano` *(Family 8)* | ✓ | — | — | Native DINOv2 | — | **+5 Bonus** (Solves ENSIT ViT collapse hypothesis) |
| **E4** | `YOLO26n-seg` + Hi-Res + SAM 2.1 | ✓ | ✓ | ✓ | — | — | **Ablation 1:** High-IoU boundary & SmallTrash gain |
| **E5** | + DINOv2 CWD Distillation | ✓ | ✓ | ✓ | ✓ | — | **Ablation 2:** Foundation semantics (`Other`/`Wood`/`Fabrics`) |
| **E6** | **`CoFoSeg-Guard-26n`** *(Full)* | ✓ | ✓ | ✓ | ✓ | ✓ | **Ablation 3 / Primary Edge Champion (3–5 seeds)** |
| **E7** | **`CoFoSeg-Guard-11n`** *(Full)* | ✓ | ✓ | ✓ | ✓ | ✓ | **Dual-Track Proof:** Beats ENSIT's `87.0%` YOLO11n-seg |
| **E8** | **`CoFoSeg-Guard-26s`** *(Small)* | ✓ | ✓ | ✓ | ✓ | ✓ | **Pareto High-Accuracy Point** |

---

## 5. High-Impact Modules & Exact File Layout

```text
greenathon 1.0/
├── GREENATHON_MASTER_PLAN.md
├── requirements.txt
├── configs/
│   ├── dataset_balanced.yaml
│   ├── mahdia_gcps.json
│   ├── versions_and_seeds.json
│   └── experiment_matrix.json
├── src/
│   ├── p1_data/
│   │   ├── eda_and_balance.py          # Leak check (MD5+pHash), stats before/after, Copy-Paste balancing
│   │   └── visual_qa.py                # High-res visual mask QA mosaics (raw vs SAM 2.1)
│   ├── p2_p3_models/
│   │   ├── cwd_distill_loss.py         # PyTorch CWD + Cosine distillation & Posidonia FP suppression
│   │   ├── colab_01_sam2_posidonia.ipynb
│   │   ├── colab_02_dinov2_extract.ipynb
│   │   ├── colab_03_train_distill.ipynb
│   │   ├── eval_generalization.py      # BePLi Dataset v2 zero-shot cross-domain evaluator
│   │   └── verify_coco_submission.py   # Strict pycocotools schema & mask validator (P4)
│   ├── p5_embedded/
│   │   ├── export_all_formats.py       # .pt -> .onnx, .tflite (FP16/INT8), .ncnn + MACs/FLOPs/Params
│   │   ├── quant_accuracy_check.py     # FP32 vs FP16 vs INT8 mAP drop evaluator
│   │   └── android_adb_bench.py        # Redmi Note 14 Pro+ ADB 640x640 FPS/p50/p95/RAM/Thermal/Power bench
│   ├── p6_automl_agent/
│   │   ├── experiment_api.py           # FastAPI runner + logger for n8n
│   │   ├── n8n_workflow_cofoseg.json   # Importable n8n workflow with Gemini Advisor
│   │   └── build_pareto_and_ablation.py# Auto-generates Pareto PNG, LaTeX ablation table & stats tests
│   └── bonus_uav_sim/
│       └── coastal_twin_uav.py         # Real Mahdia GCP UAV simulator (live ONNX, cm² area, Posidonia, TSP)
└── deliverables/
    └── report/
        └── report_template.md          # <=10-page publication-grade report template with all citations
```

---

## 6. Hour-by-Hour 3-Teammate Battle Plan (18:15 Sat → 13:00 Sun)

| Time | Teammate 1 — ML & Foundation Models *(Colab Pro L4/A100)* | Teammate 2 — Edge, Android & UAV Sim *(RTX 4050 + Redmi Note 14 Pro+)* | Teammate 3 — Data, n8n AutoML & Report *(RTX 3050)* | Hard Gate |
|---|---|---|---|---|
| **18:15 – 19:15** | Pull dataset cloud-to-cloud on Colab; verify unseen test IDs; run `eda_and_balance.py`. | Enable ADB on **Redmi Note 14 Pro+**; set up ONNX/TFLite/NCNN; test USB wattmeter + 5V/2A cable. | Launch local **n8n** + `experiment_api.py`; verify `versions_and_seeds.json`. | **Gate 1 (19:15):** Balanced split & leak check done; ADB + n8n live. |
| **19:15 – 21:15** | Train **P2 Baselines `YOLO11n-seg` (E0)** & **`YOLO26n-seg` (E1)**; validate COCO JSON export. | Export E1 to `.onnx`, `.tflite (FP16/INT8)`, `.ncnn`; run **first live 640×640 bench on Redmi Note 14 Pro+**. | Import `n8n_workflow_cofoseg.json`; run dry-run ablation & Pareto generation; generate P1 QA plates. | **Gate 2 (21:15):** Baselines done; Redmi Note 14 Pro+ verified ≥10 FPS & <150 ms! |
| **21:15 – 23:45** | Run offline **SAM 2.1 IoU-gated refinement**, **Grounding DINO *Posidonia* mining**, & **DINOv2 feature cache**; upload **Sub #1**. | Test live phone camera/replay HUD; customize **Mahdia `CoastalTwin-UAV`** with real beach tiles. | Write **Report Sections 1–3** (ENSIT Gap Analysis, Balancing, Verified 2024–2026 Citations, Architecture). | **Gate 3 (23:45):** Sub #1 verified; Teacher caches done; Phone & UAV Sim ready. |
| **23:45 – 03:15** | Run ablations **E4 → E5 → E6 (`CoFoSeg-Guard-26n`) & E7 (`CoFoSeg-Guard-11n`)** + **Bonus families** `YOLOv12n-seg` (E2) & `RF-DETR-Seg-Nano` (E3); upload **Sub #2**. | Complete **Mahdia `CoastalTwin-UAV`** (+10 bonus) with live ONNX inference, $cm^2$ area, *Posidonia* map, and TSP cleanup route. | Pipe E0–E7 through **n8n AutoML**; auto-build Pareto frontier & per-class (`Other`/`Wood`/`Fabrics`) charts; prep **BePLi v2** eval. | **Gate 4 (03:15):** ENSIT `87.0%` surpassed & ≥+5 mAP gain proven; 4 families done! |
| **03:15 – 06:30** | Run **3–5 seeds (`42, 123, 2026`, `7, 99`)** of final champion + **E8 (`CoFoSeg-Guard-26s`)**; run BePLi v2 eval; upload **Sub #3**. | Swap final champion weights into `.onnx`/`.tflite`/`.ncnn`; log **FP32/FP16/INT8 mAP drop**, **MACs/FLOPs/Params**, & **3-min thermal + USB wattmeter run**. | Populate final multi-seed `mean ± std`, Wilcoxon/t-test, Pareto curve, and n8n workflow diagram into Report. | **Gate 5 (06:30):** Multi-seed stats locked; final Redmi Note 14 Pro+ metrics logged. |
| **06:30 – 08:45** | Error analysis (`Other`/`Wood`/`Fabrics` gains + *Posidonia* FP drop %); upload **Sub #4**; short rest rotation. | **Dry-run 15-min Jury Measurement** twice; verify Redmi Note 14 Pro+ at **100% battery** + 5V/2A cable. | Finalize **≤10-page PDF Report** & **5-min Pitch Deck**; verify reproducibility bundle. | **Gate 6 (08:45):** 100% ready for 09:00 AM Jury Embedded Slot! |
| **09:00 – 12:00** | **15-min Jury Embedded Slot**; run `verify_coco_submission.py` & upload final **Sub #5 (`NomEquipe_predictions.json`)**. | Live `640×640` Redmi Note 14 Pro+ benchmark + USB wattmeter + live HUD demo in front of jury. | Plug jury-witnessed metrics into Report Table 4; build final single ZIP deliverable; rehearse 5-min pitch ×3. | **Gate 7 (12:00):** Final ZIP + Sub #5 submitted before 13:00! |

---

## 7. Verified Research References (2021–2026)

1. **ENSIT Dataset:** Seddik, H., Harrazi, M., Chaouachi, R. S., Zaaboub, N., Ouerghie, R., & Aouadi, A. (2026). *TUN-MED-MAR-UAV-LITTER v1.0*. ENSIT RIFTSI Lab, Zenodo DOI: `10.5281/zenodo.21965497`.
2. **RIFTSI Edge YOLO26:** Harrazi, M., & Seddik, H. (2026). *Lightweight YOLO26 with a MobileNetV3 Backbone for Floating Marine Debris Detection*. IEEE 2026.
3. **RIFTSI UAV & Posidonia:** Chaouachi, R. S., Harrazi, M., Seddik, H., Zaaboub, N., & Ouerghie, R. (2026). *Establishing a First Tunisian National Real-Image Database from the Mediterranean Sea Coastal Drone Aerial Survey for Marine Litter Detection and Classification*. *Int. J. of Environment and Waste Management*.
4. **RIFTSI Classification:** Aouadi, A., & Seddik, H. (2025). *Customized DenseNet201 Architecture for Enhanced Waste Classification*. *IEEE ASYU 2025*.
5. **External Benchmark:** Hidaka, M., et al. (2023). *BePLi Dataset v2: Beach Plastic Litter Dataset Version 2*. SEANOE, DOI: `10.17882/96963`.
6. **Comparative UAV Study:** Martin, C., et al. (2021). *Enabling a large-scale assessment of litter along Saudi Arabian Red Sea shores by combining drones and machine learning*. *Environmental Pollution*, DOI: `10.1016/j.envpol.2021.116730`.
7. **Posidonia + UAV Litter:** Zaaboub, N., et al. (2023). *Using unmanned aerial vehicles (UAVs) and machine learning techniques for the assessment of Posidonia debris and marine (plastic) litter on coastal ecosystems*. *Regional Studies in Marine Science*.
8. **SAM 2:** Ravi, N., et al. (Meta AI, 2024). *SAM 2: Segment Anything in Images and Videos*. `arXiv:2408.00714`.
9. **DINOv2:** Oquab, M., et al. (Meta AI, TMLR 2024). *DINOv2: Learning Robust Visual Features without Supervision*. `arXiv:2304.07193`.
10. **YOLO26:** Ultralytics (2025/2026). *YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection*. `arXiv:2509.25164`.
11. **RF-DETR:** Roboflow Research & CMU (ICLR 2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. `arXiv:2511.09554`.
12. **YOLOv12 & YOLOv13:** Tian et al. (NeurIPS 2025), *YOLOv12* (`arXiv:2502.12524`); Lei et al. (2025), *YOLOv13* (`arXiv:2506.17733`).
13. **D-FINE & DEIM:** Peng et al. (ICLR 2025 Spotlight), *D-FINE* (`arXiv:2410.13842`); Huang et al. (CVPR 2025), *DEIM* (`arXiv:2412.04234`).
14. **Dense Knowledge Distillation:** Shu, C., et al. (ICCV 2021). *Channel-wise Knowledge Distillation for Dense Prediction* (`arXiv:2011.13256`); *DSU-Net: DINOv2 + SAM2 Multi-scale Feature Enhancement* (arXiv, Mar 2025).
15. **Small-Object UAV Detection:** Akyon et al. (ICIP 2022), *SAHI* (`arXiv:2202.06934`); Wang et al. (2022), *NWD* (`arXiv:2110.13389`).

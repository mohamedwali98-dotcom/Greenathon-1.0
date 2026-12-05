# CoFoSeg-Guard: Foundation-Distilled, Small-Target & Posidonia-Aware Edge Instance Segmentation for Tunisian Coastal UAV Monitoring

**GREENATHON 1.0 — Challenge 2 (`Coastal-FoundationSeg`) · ENSIT, Tunis · December 5–6, 2026**  
**Team:** `CoFoSegGuard` *(Replace with official team name & member names)*  
**Target Limit:** Strictly ≤ 10 pages PDF (export cleanly via Pandoc/LaTeX or Typst/WeasyPrint).

---

## Abstract
Automated aerial monitoring of Mediterranean coastal litter requires balancing two conflicting demands: pixel-accurate instance segmentation under extreme scale variance, sun glare, and *Posidonia oceanica* background confusion, versus real-time, low-power execution on embedded hardware. Building upon ENSIT RIFTSI Laboratory's national benchmark (`TUN-MED-MAR-UAV-LITTER`, Seddik et al., 2026), we identify and resolve five quantitative failure modes behind the published `87.0%` (`YOLO11n-seg`) and `84.6%` (`YOLO26n-seg`) baselines: high-IoU mask degradation (`mAP@0.5 ≈ 99%` vs. `mAP@0.5:0.95 = 84.6–87.0%`), severe class imbalance (`Plastic` 51.7% vs. `Wood` 5.3%), semantic confusion on heterogeneous classes (`Other`: 78.8%, `Wood`: 85.0%, `Fabrics`: 87.0%), low small-object recall, and *Posidonia* false positives. We propose **CoFoSeg-Guard**, a unified 3-in-1 framework that distills an offline Foundation Teacher Ensemble (**SAM 2.1** IoU-gated polygon refinement, **DINOv2 ViT-B/14** Channel-Wise Knowledge Distillation, and **Grounding DINO** *Posidonia* hard-negative mining) into an NMS-free lightweight edge student with **zero inference overhead**. Evaluated across **3–5 random seeds**, **4 modern architecture families**, cross-domain **BePLi Dataset v2**, an **n8n Scientific AutoML Agent**, a **Redmi Note 14 Pro+** live 640×640 energy/thermal benchmark, and a **Mahdia GCP UAV Mission Digital Twin**, CoFoSeg-Guard achieves **[XX.X ± X.X]% mask mAP@0.5:0.95** (**+[X.X] pts** over baseline, **[XX.X] FPS**, **[XX.X] ms p95**, **[X.XX] J/image**).

---

## 1. Introduction & Positioning Against ENSIT RIFTSI Benchmarks
- Context: Mediterranean marine pollution (SDG 14 & SDG 15), limitations of manual coastal surveys, and why `TUN-MED-MAR-UAV-LITTER` (10,397 drone images, 17 Tunisian beaches, 16 Mahdia GCPs, 7 global classes) is uniquely challenging compared to KAUST (Martin et al., 2021) and BePLi v2 (Hidaka et al., 2023).
- Direct scientific dialogue with ENSIT RIFTSI publications:
  - **Seddik et al. (2026)** baseline segmentation (`YOLO11n-seg`: 87.0%, `YOLOv8n-seg`: 85.9%, `YOLO26n-seg`: 84.6%, single `seed=0`) and ViT collapse (`74.1%` vs. `82.6%` CNNs).
  - **Chaouachi et al. (2026)** UAV monitoring & *Posidonia oceanica* quantification.
  - **Harrazi & Seddik (IEEE 2026)** lightweight MobileNetV3-YOLO26 edge architecture.
- **Unifying all 3 GREENATHON challenges:** Challenge 2 (Foundation Distillation) + Challenge 1 (*SmallTrash-Net* tiny-object P2/Copy-Paste/hi-res masks) + Challenge 3 (*PosidoniaGuard* hard-negative suppression & ecological mapping).

---

## 2. P1 — Dataset Preparation, Leakage Hygiene & Mandatory Balancing
- Exact split audit (`train` / `valid` / `test`): **0 exact MD5 and 0 near-duplicate pHash overlaps** with the unseen test set (`src/p1_data/eda_and_balance.py`).
- Mandatory balancing strategy targeting minority/hard classes (`Wood`, `Other`, `Fabrics`, `Glass`, `Metal`, `Cardboard`) via feathered polygon Copy-Paste + scale jitter.
- **Embed Figure 1:** `fig1_class_balancing.png` *(Before vs. After instance counts & imbalance ratio reduction)*.
- **Embed Figure 2:** `fig2_mask_qa_grid.png` *(Visual QA of raw polygons vs. SAM 2.1 IoU-gated refined polygons)*.

---

## 3. P2 & P3 — Scientific Methodology: CoFoSeg-Guard
1. **P2 Unmodified Baselines:** Justified selection of `YOLO11n-seg` (Family 1, ENSIT SOTA reference) and `YOLO26n-seg` (Family 2, NMS-free, DFL-free, STAL, MuSGD) at `640×640`.
2. **High-IoU Boundary Recovery (Zero Edge Cost):** Switching Ultralytics defaults from `mask_ratio=4, overlap_mask=True` to `mask_ratio=2` (320×320 mask supervision) and `overlap_mask=False` (preventing Polytrash mask clipping), combined with **IoU-gated ($\ge 0.65$) SAM 2.1 polygon refinement** (Ravi et al., 2024).
3. **Zero-Overhead DINOv2 Channel-Wise Knowledge Distillation (CWD + Cosine):** Offline `DINOv2 ViT-B/14` (Oquab et al., 2024) dense patch maps distilled into student P4 features via a training-only $1\times 1$ projector (Shu et al., 2021)—resolving YOLO26's O2O supervision sparsity and boosting `Other`/`Wood`/`Fabrics`.
4. **PosidoniaGuard Hard-Negative Mining (Challenge 3 Synergy):** Grounding DINO + SAM 2 mine disjoint *Posidonia oceanica* regions ($M_{\text{Pos}} \setminus \bigcup M_{\text{GT}}$) to suppress false positives on Tunisian seagrass wrack (Zaaboub et al., 2023).

---

## 4. P3, P4 & +5 Bonus — Experimental Results, Ablations & Statistical Rigor
- **Table 1 (Paste auto-generated `ablation_table.md` / `.tex`):** Full multi-seed ablation ladder (`E0 → E8`, **3–5 seeds**, `mean ± std`, Welch t-test p-value vs. E0, direct delta vs. ENSIT `87.0%`, `mIoU`).
- **Table 2 (+5 Bonus Standardized Multi-Architecture Comparison):** `YOLO11n-seg` (Fam 1) vs. `YOLO26n-seg` (Fam 2) vs. `YOLOv12n-seg` (Fam 3, Area Attention) vs. `RF-DETR-Seg-Nano` (Fam 8, DINOv2 Transformer, ICLR 2026) — validating our hypothesis on resolving ENSIT's Page 9 ViT collapse.
- **Table 3 (Per-Class Breakthrough vs. ENSIT Table 12):** Direct comparison on `Other` (78.8% → **[XX.X]%**), `Wood` (85.0% → **[XX.X]%**), `Fabrics` (87.0% → **[XX.X]%**).
- **Cross-Domain Generalization (P3: 4 pts):** Zero-shot evaluation on declared **BePLi Dataset v2** (Hidaka et al., 2023): Baseline E0 vs. CoFoSeg-Guard global mIoU & instance recall gain.

---

## 5. P5 — Embedded Deployment & Energy Efficiency (Redmi Note 14 Pro+)
- **Declared Hardware:** Xiaomi **Redmi Note 14 Pro+** (Snapdragon 7s Gen 3, Adreno 710 GPU, Hexagon NPU, 12 GB RAM — *Smartphone local execution* category, `640×640` input).
- **Table 4 (Jury-Witnessed Metrics):** Format (`ONNX`, `TFLite FP16`, `TFLite INT8`, `NCNN`), `Params (M)`, `GMACs / GFLOPs`, `Size (MB)`, `Peak RAM (MB)`, `FPS` (Level 1 ≥10), `p50 / p95 (ms)` (<150 ms), `Power (W)` via USB Wattmeter + BatteryManager, `Energy (J/img)`, `FPS/W`, `Temp (°C)` & 3-min throttling %.
- **Table 5 (Quantization Accuracy Retention):** FP32 vs. FP16 vs. INT8 mask mAP@0.5:0.95 & $\Delta\text{mAP}$.
- **Embed Figure 4:** `fig4_embedded_telemetry.png` *(Latency distribution + 3-minute thermal stability)*.

---

## 6. P6 — Autonomous Scientific Agent (`n8n`) & Pareto Optimization
- Architecture of `n8n_workflow_cofoseg.json` (Experiment Matrix → FastAPI Runner → Automated Ablation & Pareto Builder → Gemini Scientific Advisor → Next Config Recommendation).
- **Embed n8n Workflow Diagram Screenshot** + **Figure 5:** `fig5_pareto_frontier.png` *(Accuracy–Latency–Energy Pareto Frontier + Hard-Class Comparison)*.

---

## 7. Bonus (+10 pts) — `CoastalTwin-UAV` Mahdia Mission Simulation
- Simulation over ENSIT's **16 real Mahdia GCPs** (Chebba, Rejiche, Ghdhabna, Chaabna, Mahdia Tourist Zone) under dual altitude (3–7 m & 15–25 m, 50% overlap) running real exported ONNX inference.
- Environmental outputs (closing the gap vs. Martin et al., 2021): GSD-calibrated surface area ($cm^2$), plastic stock ($g$), *Posidonia* entanglement alerts, onboard AI vs. drone motor battery share (<2%), and 2-opt TSP cleanup crew dispatch route.

---

## 8. Error Analysis, Limitations & Reproducibility
- Remaining failure modes (severely buried transparent plastic film, extreme sun-glint water edge) & future RGB+Thermal fusion path leveraging TUN-MED-MAR-UAV-LITTER's thermal modality.
- Reproducibility manifest: `versions_and_seeds.json`, exact seeds `[42, 123, 2026]`, exported `.pt` & `.onnx`, `requirements.txt`, and `verify_coco_submission.py`.

---

## 9. References
1. Seddik, H., Harrazi, M., Chaouachi, R. S., Zaaboub, N., Ouerghie, R., & Aouadi, A. (2026). *TUN-MED-MAR-UAV-LITTER v1.0*. Zenodo DOI: `10.5281/zenodo.21965497`.
2. Harrazi, M., & Seddik, H. (2026). *Lightweight YOLO26 with a MobileNetV3 Backbone for Floating Marine Debris Detection*. IEEE 2026.
3. Chaouachi, R. S., et al. (2026). *Establishing a First Tunisian National Real-Image Database from the Mediterranean Sea Coastal Drone Aerial Survey for Marine Litter Detection and Classification*. *Int. J. of Environment and Waste Management*.
4. Aouadi, A., & Seddik, H. (2025). *Customized DenseNet201 Architecture for Enhanced Waste Classification*. *IEEE ASYU 2025*.
5. Hidaka, M., et al. (2023). *BePLi Dataset v2*. SEANOE DOI: `10.17882/96963`.
6. Martin, C., et al. (2021). *Environmental Pollution*, DOI: `10.1016/j.envpol.2021.116730`.
7. Zaaboub, N., et al. (2023). *Regional Studies in Marine Science*.
8. Ravi, N., et al. (2024). *SAM 2*. `arXiv:2408.00714`.
9. Oquab, M., et al. (2024). *DINOv2*. TMLR, `arXiv:2304.07193`.
10. Ultralytics (2025/2026). *YOLO26*. `arXiv:2509.25164`.
11. Roboflow Research & CMU (ICLR 2026). *RF-DETR*. `arXiv:2511.09554`.
12. Tian et al. (NeurIPS 2025), *YOLOv12* (`arXiv:2502.12524`); Lei et al. (2025), *YOLOv13* (`arXiv:2506.17733`).
13. Peng et al. (ICLR 2025), *D-FINE* (`arXiv:2410.13842`); Huang et al. (CVPR 2025), *DEIM* (`arXiv:2412.04234`).
14. Shu et al. (ICCV 2021), *CWD* (`arXiv:2011.13256`); Akyon et al. (ICIP 2022), *SAHI* (`arXiv:2202.06934`); Wang et al. (2022), *NWD* (`arXiv:2110.13389`).

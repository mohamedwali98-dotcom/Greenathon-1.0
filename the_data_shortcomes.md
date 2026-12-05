# The Data Shortcomes — `TUN-MED-MAR-UAV-LITTER` (P1 Audit)

This document details the **7 structural, statistical, and domain shortcomings** identified in the raw Roboflow `COCO Segmentation` export of `TUN-MED-MAR-UAV-LITTER` (7,624 `train`, 475 `valid`, and 1,440 `test` images; 20,767 polygon annotations), combined with visual QA inspection (`p1_visual_qa_grid.jpg`) and the organizers' baseline benchmark report.

---

## Category I — Data Integrity & Split Contamination Problems

### Problem 1 — Severe Cross-Split Data Leakage (Train–Test & Train–Valid Contamination)
* **Quantitative evidence:** 1,114 out of 1,233 unique `test` stems (**90.3%**) and 399 out of 448 unique `valid` stems (**89.1%**) also appear inside `train`, confirmed by **788** perceptual `dHash` near-duplicates ($\le 5$ bits) between `train` and `test` and **267** between `train` and `valid`.
* **Spatial tiling overlap:** Filenames such as `frame_1680_patch_2240_640` and `renamed_DJI_0287_tile_4_5` originate from parent drone frames sliced with **50% tiling overlap**, allowing adjacent tiles of the same physical litter cluster to leak across splits even when tile filenames differ.
* **Root cause:** Roboflow augmentations (`.rf.<hash>` variants) were generated *before* randomly partitioning the dataset into `train`, `valid`, and `test`, sending augmented siblings of identical images into opposite splits.
* **Project impact:** Directly violates the P1 requirement that the test set contain strictly unseen images (*images jamais vues à l'entraînement et à la validation*), artificially inflates internal validation/test scores, and conceals overfitting until final P4 jury evaluation.

### Problem 2 — Pre-Baked Augmentation Redundancy & Synthetic Border Artifacts
* **Dataset inflation:** Raw `train` contains 7,624 images derived from only **3,463 unique source stems** ($2.2\times$ augmentation ratio), while `valid` ($1.06\times$: 475 images / 448 stems) and `test` ($1.17\times$: 1,440 images / 1,233 stems) also include augmented duplicates instead of purely raw frames.
* **Visual duplicates & border-cropping label drift:** Visual QA exposes horizontally mirrored duplicates inside `train` (Row 1 Col 1 vs. Row 1 Col 4 in `p1_visual_qa_grid.jpg`), where an orange metal can is annotated as `Metal` in one copy and cropped out at the edge in the other.
* **Synthetic border wedges:** Multiple raw tiles contain artificial black triangular corner wedges (Row 1 Col 2, Row 1 Col 3, Row 3 Col 4) left over from prior Roboflow rotation transforms.
* **Project impact:** Applying standard oversampling on top of pre-augmented siblings compounds memorization without adding true visual diversity and teaches the network synthetic corner artifacts absent from real UAV feeds.

---

## Category II — Class Distribution & Statistical Imbalance Problems

### Problem 3 — Extreme Multi-Class Imbalance (Instance Level)
* **Severe majority dominance:** Across raw `train` (16,362 annotations), `Plastic` dominates with **~8,000 instances**, whereas `Wood` (~830), `Metal` (~1,070), and `Cardboar` (~1,130) sit **$7\times$ to $9.5\times$** lower, followed by `Glass` (~1,600), `Other` (~1,630), and `Fabrics` (~2,010).
* **Formal statistical failure:** Raw `train` fails every uniformity benchmark: Imbalance Ratio $IR = 9.52$, Gini Index $G = 0.417$, Pielou Evenness $J' = 0.815$, Multi-Class Imbalance Degree $ID = 5.361$ (proving **6 of 7 classes** fall below the 14.3% uniform share), Cohen's $w = 1.005$ (extreme deviation; $> 0.50$ is severe), Jensen-Shannon Divergence $D_{JS} = 0.1144\text{ bits}$, and Total Variation Distance $TVD = 0.347$. Both `valid` ($IR = 10.77$, $G = 0.454$, $J' = 0.788$, $w = 1.076$) and `test` ($IR = 8.99$, $G = 0.419$, $J' = 0.814$, $w = 1.010$) replicate the exact same skew.
* **Project impact:** Violates the mandatory P1 class-balancing requirement and biases both classification and mask-prediction heads toward `Plastic` while starving minority debris classes.

### Problem 4 — Instance-Count vs. Pixel-Area Discrepancy (Multi-Granularity Skew)
* **Dominant pixel budget:** `Plastic` alone accounts for **~48.3%** of all annotated mask pixels—nearly **$3.4\times$** the 14.3% uniform target.
* **Divergent class area profiles:**
  * `Fabrics` holds ~2,010 instances ($4\times$ fewer than `Plastic`) yet already exceeds the 14.3% uniform threshold in pixel share (**~15.5%**) because textiles and clothing occupy large surface areas.
  * `Other` has more instances (~1,630) than `Cardboar` (~1,130) or `Metal` (~1,070), yet a *smaller* pixel share (**~6.3%** vs. ~6.7% and ~6.9%) because items such as ropes and fragments are thin and narrow.
  * `Wood` is doubly starved at both instance (~830) and pixel-area (**~5.5%**) levels.
* **Project impact:** Balancing solely by image or instance count without monitoring pixel area risks over-inflating large-area classes (`Fabrics`) while leaving thin/small classes (`Other`, `Wood`) under-supervised in per-pixel segmentation loss.

### Problem 5 — Multi-Label Co-Occurrence Entanglement ("Polytrash" Coupling)
* **Mixed-class frames:** Real coastal scenes average ~2.2 objects per image and frequently feature "polytrash" clusters where minority classes (`Wood`, `Metal`, `Fabrics`) appear alongside `Plastic` in the same frame.
* **Naive oversampling trap:** Duplicating entire images containing rare classes simultaneously multiplies co-occurring `Plastic` instances, preventing $IR$, $G$, and Cohen's $w$ from converging toward uniformity.
* **Project impact:** Rules out naive image-level oversampling and requires **instance-level balancing** (such as zero-overlap Polygon Copy-Paste) that lifts rare classes without inflating `Plastic`.

---

## Category III — Schema Hygiene & Domain-Specific Visual Problems

### Problem 6 — Export Schema Quirks & Minor Annotation Hygiene Issues
* **Ghost parent category (`0:objects`):** Every raw split JSON includes an empty Roboflow parent category at `id: 0`, shifting the 7 active litter classes to IDs `1..7`.
* **Class-name typo (`Cardboar`):** Class 1 is spelled `Cardboar` (missing the trailing `d`) rather than `Cardboard` in the Roboflow metadata.
* **Coarse 4-point polygons:** Although overall polygon geometry is valid (**0** empty segmentations, **0** zero-area masks, **0** self-intersections, and spatial evenness $J'_{\text{spatial}} = 0.999$), `audit.py` flagged **11** suspicious 4-point box-like polygons (`7` in `train`, `1` in `valid`, `3` in `test`).
* **Project impact:** Leaving `0:objects` unstripped breaks zero-indexed YOLO-seg label files and injects an empty class into `mAP`/`mIoU` averages; overlooking the `Cardboar` typo causes silent class-mapping mismatches when merging external datasets (e.g., BePLi v2) or generating P4 COCO JSON submissions.

### Problem 7 — Coastal UAV Visual Ambiguity & Hard-Class Generalization Limits
* **Weakest semantic categories:** The organizers' benchmark results show `Other` (**74.1%–78.8%** mask mAP@50-95; **0.7421** F1) and `Wood` (**79.2%–85.0%** mask mAP@50-95) are the hardest classes to segment accurately, while `Fabrics` (**0.8488** F1) suffers from high texture variability.
* **Camouflage, clutter & tiny scales:** Litter is frequently partially buried in yellow/white sand, occluded by rocks, or visually blended with *Posidonia oceanica* seagrass balls and shadows, while small items (e.g., bottle caps) occupy a tiny fraction of a $640 \times 640$ frame.
* **Recall gap & ViT sensitivity:** Organizers reported detection recall (**74.4%–76.5%**) lagging well behind precision (**80.9%–83.8%**) due to missed small and overlapping objects, and standalone ViTs severely underperforming CNNs (**74.1%** vs. **82.6%** mean Top-1 accuracy) under this class imbalance and small-object regime.
* **Project impact:** Requires scale-preserving balancing (verified via two-sample Kolmogorov-Smirnov and Wasserstein-$W_1$ tests) and directly motivates transferring global material semantics from foundation teachers (`SAM 2` / `DINOv2`) into a lightweight CNN/YOLO student in P2–P3.

---

## Summary Matrix

| Problem | Category | Severity | Key Audit Indicator | Addressed In |
| :--- | :--- | :---: | :--- | :--- |
| **P1. Cross-Split Leakage** | Data Integrity | Critical | 90.3% `test` & 89.1% `valid` stem overlap; 788 `dHash` duplicates | P1 (`p1_build_balanced.py`) |
| **P2. Pre-Baked Aug & Artifacts** | Data Integrity | High | $2.2\times$ aug ratio; mirrored duplicates; black rotation corners | P1 (`p1_build_balanced.py`) |
| **P3. Instance Imbalance** | Distribution | Critical | $IR = 9.52$, $G = 0.417$, $ID = 5.361$, $w = 1.005$ | P1 (`p1_build_balanced.py`) |
| **P4. Instance vs. Pixel Skew** | Distribution | High | `Plastic` 48.3% px; `Fabrics` 15.5% px; `Wood` 5.5% px | P1 (Monitor both granularities) |
| **P5. Co-Occurrence Coupling** | Distribution | High | ~2.2 objects/img "polytrash" scenes inflate `Plastic` on copy | P1 (Instance Copy-Paste) |
| **P6. Schema & Polygon Hygiene** | Schema Hygiene | Medium | `0:objects` ghost class; `Cardboar` typo; 11 4-pt polygons | P1 (ID normalization + QA) |
| **P7. UAV Visual Ambiguity** | Domain / Visual | High | `Other` 74–79% mAP; recall gap; ViT drop (74.1% vs. 82.6%) | P2–P3 (SAM 2 / DINOv2) |
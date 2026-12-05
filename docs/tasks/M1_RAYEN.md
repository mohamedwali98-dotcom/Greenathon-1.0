# Rayen — M1 · Data & Foundation Models

Extracted from `WINNING_PLAN.md` (the full plan wins if the two differ).

## Points you own

| Part | Criterion | Pts | What we hand the jury | Ready by |
|---|---|---|---|---|
| **P1** | Dataset stats + balancing, distribution before/after | 2 | `figures/p1_class_balance.png` (instances & images per class, before/after) + `tables/p1_stats.csv` | Sat 20:15 |
| **P1** | Test set never seen in train/val | 2 | `tables/p1_split_audit.csv` (exact-hash + near-duplicate audit) + frozen `splits/test_manifest.csv` | Sat 21:00 |
| **P1** | Visual mask-quality check | 1 | `figures/p1_mask_qc_grid.png` + SAM 2 vs polygon IoU histogram + list of fixed labels | Sat 23:00 |
| **P3** | ≥ 1 foundation-model method implemented | 6 | FM2 (SAM 2 pseudo-annotation for copy-paste), FM3 (DINOv2 → student distillation), FM4 (open-vocabulary detector) | Sun 01:00 |
| **P3** | Generalization on never-seen images | 4 | Official test + near-duplicate-free subset + cross-domain set | Sun 07:00 |
| **P3** | Originality: drone-image justification + state of the art | 5 | Report §2–§4 (nadir view, small objects, Posidonia/sand/rock backgrounds, long tail) | Sun 09:00 |
| **P7** | Report ≤ 10 pages | 3 | PDF that mirrors the grading grid | Sun 11:30 |

## Your timeline

| Time | Rayen |
|---|---|
| **Sat 19:00–20:15** | Download (Roboflow v1 + Kaggle), stats, exact/near-duplicate audit, **balanced_v1** |
| **20:15 — Gate 1** | Hand over balanced_v1 |
| **20:15–23:00** | SAM 2 audit (P1 QA) → FM2 bank + paste generator |
| **23:00 — Gate 2** | FM2 data ready |
| **23:00–01:00** | FM3 DINOv2 distillation pre-stage; FM4 if ahead |
| **01:00 — Gate 3** | — |
| **01:00–04:00** | **Sleep 01:00–04:00** |
| **04:00–06:30** | Generalization sets, report §2–§4 + figures |
| **06:30 — Freeze 1** | — |
| **06:30–08:30** | Report results sections |
| **08:30 — Freeze 2** | — |
| **09:00–12:00** | Report PDF (≤ 10 p) |
| **12:00–13:00** | Upload check |
| **13:00–16:00** | Pitch Q&A on method |

## Conventions

Conventions: every command runs from the repo root. `E` = epoch budget fixed at Gate 1. `SPLITS` = `train/valid/test` of **Roboflow v1** (§2.1) unless stated. Every run writes `results/<exp>_s<seed>.json`; nothing else counts as a result.

## Your tasks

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

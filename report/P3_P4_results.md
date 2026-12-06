# P3 / P4 results: segmentation model on the balanced 7-class dataset

Data: the team's balanced 5D dataset in YOLO-seg format (train 5681, valid 457, test 262), derived from the
Mediterranean coastal litter dataset (CC BY 4.0). All numbers are on the **test split**, unless marked val.
Model: YOLO11n-seg (2.8 M params, phone target), imgsz 640, batch 16, AdamW, RTX 3050 6 GB laptop.

## Leak-free test split (generalization)

`data/leak_check.py` compares every test image with every train and val image by perceptual hash (dHash,
near-duplicate = Hamming distance ≤ 5): **0 / 262** test images have a near-duplicate in train (min distance 10,
median 17) and 0 / 262 in val (`results/p1_leak_check.csv`). The scores below measure generalization to unseen
images, not memorisation.

## P3 ablation (`tables/p3_ablation_full.csv`, `figures/p3_ablation.png`)

| Row | Change | Test mask mAP50-95 | COCO mask mAP50-95 | COCO mask mAP50 | mIoU | Val mask mAP50-95 |
|---|---|---|---|---|---|---|
| R0 | baseline (P2), 25 ep | 52.0 | 51.3 | 70.0 | 59.7 | 55.7 |
| R1 | + hi-res masks (mask_ratio 2, no overlap) | 51.6 | 50.7 | 71.2 | 61.1 | 54.8 |
| R2 | + SAM 2.1 audited copy-paste | 51.9 | 51.8 | 70.7 | 63.7 | 56.5 |
| R3 | R1 + R2 | 51.1 | 51.1 | 69.6 | 60.2 | 55.9 |
| R0 50 | baseline, +25 ep warm restart (control) | 52.5 | **53.1** | 71.6 | **63.4** | 57.4 |
| **R4** | R2, +25 ep warm restart (**final**) | **52.7** | 52.8 | **71.9** | 63.3 | **57.6** |

"Test mask mAP50-95" is the Ultralytics validator; "COCO" is pycocotools segm on native-resolution RLE masks
(the P4 protocol, `eval/evaluate.py`). mIoU: semantic rasterisation, mask threshold 0.45 chosen on val.
All rows: seed 0, deterministic, identical hyper-parameters except the change named.

**What the ablation shows**

1. **Training budget is the lever.** At 25 epochs every validation curve was still rising about 1 point per
   epoch. Continuing training for 25 more epochs raises COCO mask mAP by about **+1.5 to +1.8** and mIoU by about **+3.5**
   over the P2 baseline, for both the baseline and the copy-paste model.
2. **SAM 2.1 copy-paste:** at equal budget (R4 vs R0 50) it is neutral on mask mAP (+0.2 Ultralytics,
   −0.3 COCO, +0.2 val), +1.1 box mAP50-95, and helps Wood (+3.0), Fabrics (+4.0), Metal (+2.1), but costs
   Cardboard (−6.0). At 25 epochs it gives the largest mIoU gain of any single change (+3.9).
3. **Hi-res masks (R1)** improve mask mAP50 (+1.5) and mIoU (+1.3) but not mAP50-95; combined with copy-paste
   (R3) the two do not add up.
4. Differences under ~1 point are within single-seed noise; seeds 1–2 of R0 and R3 are prepared
   (`docs/tasks/SEEDS_RUN.md`) for the teammates' GPUs.

### SAM 2.1 pseudo-annotation audit (`figures/p3_sam_audit.png`)

SAM 2.1 (tiny), prompted with each ground-truth box of the train split, reproduces the polygon with
**median IoU 0.927** over 2155 instances. 97.8 % pass the 0.7 gate. Accepted cut-outs (300 per class) are
pasted 1–3 per image, rare classes favoured, onto 1500 synthetic training images, with SAM-mask labels
(`fm/sam_copypaste.py`, `results/fm_copypaste_stats.csv`, examples in `figures/p3_copypaste_examples.png`).

## Per class (`tables/p3_per_class.csv`, `figures/p3_per_class.png`)

Final R4 vs P2 baseline, test mask mAP50-95: Wood +3.8, Fabrics +1.7, Glass +1.4, Plastic +1.4, Metal +1.3,
Other −0.2, Cardboard −4.6. "Other" (22 %) and "Fabrics" (38 %) stay the weakest classes.

## P4 submission

`results/p4/CoFoSegGuard_predictions.json`: COCO results format, RLE masks, ≤ 100 detections per image, conf ≥ 0.001,
262 / 262 test images, 7 categories. Model: R4 `best.pt` (chosen on **val**, 57.6 vs 57.4 for the control).
Scored with `eval/evaluate.py`: **segm mAP50-95 52.8, mAP50 71.9, mIoU 63.3** (`results/p4/metrics_test.json`).

For the official test COCO file, run
`python eval/evaluate.py --weights <best.pt> --images <test images> --gt-json <official annotations>
--submission CoFoSegGuard_predictions.json` so that image and category ids follow the official file.

## Reproduce

```
python data/leak_check.py --data D:/datasets/rayen5d.yaml
python fm/sam_copypaste.py --data D:/datasets/rayen5d.yaml
python agent/agent.py --queue agent/queue.yaml --cmd "\"{python}\" train/run_exp.py --exp {exp} --seed {seed} --epochs 25 --data-root D:/datasets --project D:/datasets/runs"
python train/run_exp.py --exp R4_fmcp_long --seed 0 --epochs 25 --data-root D:/datasets --project D:/datasets/runs
python train/run_exp.py --exp R0_long --seed 0 --epochs 25 --data-root D:/datasets --project D:/datasets/runs
python report/make_p3p4.py --final R4_fmcp_long && python report/make_fm_figs.py
```

## Limits and next steps

- n = 1 seed per row; no p-values yet. Seeds 1–2 of R0 and R3 remain to be run.
- The +5 points target needs more than this budget: 100-epoch schedules or a larger model (YOLO11s-seg) are the
  next candidates; both cost phone latency (P5) or GPU time.

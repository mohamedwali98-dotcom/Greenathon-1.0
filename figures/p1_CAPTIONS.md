# P1 figures (dataset, balancing, quality) — source: Rayen's final bilan, data/balanced_dataset/plots and reports/

- `p1_class_balance.png` — instances and mask pixels per class, before vs after balancing (P1 balancing, 2 pts).
- `p1_imbalance_dashboard.png` — imbalance ratio and class-uniformity metrics before/after.
- `p1_leakage.png` — train/val/test leakage audit and border-artifact check (test never seen in train/val, 2 pts). Our own dHash audit (`results/p1_leak_check.csv`): 1 of 262 test images has a train near-duplicate at Hamming ≤ 10.
- `p1_mask_qc_grid.jpg` — visual mask-quality grid over classes (visual check, 1 pt); SAM 2.1 vs polygon IoU in `figures/p3_sam_audit.png` (median IoU 0.927).

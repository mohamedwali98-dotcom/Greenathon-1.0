# Ayoub — M2 · Training, Evaluation & Agent hand-off

Extracted from `WINNING_PLAN.md` (the full plan wins if the two differ).

## Points you own

| Part | Criterion | Pts | What we hand the jury | Ready by |
|---|---|---|---|---|
| **P2** | Baseline from the 8 families, no foundation model | 3 | YOLO11n-seg, default hyper-parameters, our balanced data, 3 seeds | Sat 23:00 |
| **P2** | Validation results + justified network/size/hyper-params | 2 | Table + 5-line justification (Pi latency, 640 = jury input, epoch budget) | Sat 23:30 |
| **P3** | Mask-mAP gain vs P2 (≥+5 → 6 · +2…+5 → 4 · 0…+2 → 2) | 6 | Test mask mAP50-95, mean over seeds, student vs baseline, same budget | Sun 06:30 |
| **P3** | Generalization on never-seen images | 4 | Official test + near-duplicate-free subset + cross-domain set | Sun 07:00 |
| **P3** | Ablation table, gain of each contribution | 5 | `tables/p3_ablation.csv` built automatically by the agent | Sun 07:00 |
| **P3** | 3–5 seeds, mean ± std | 4 | `results/seeds_test.csv` + 95 % CI + Welch t-test | Sun 07:00 |
| **P4** | Test mask mAP50-95 (rank: 7 · 5 · 4 · 2) | 7 | `NomEquipe_predictions.json` from the final student | Sun 06:30 (final ≤ 11:30) |
| **P4** | Test mIoU | 3 | Our mIoU script + number in the report | Sun 07:00 |
| **P7** | Code, params, versions, seeds | 4 | Repo + `params_versions/` + one-command reproduce | Sun 11:00 |
| **Bonus** | Multi-architecture comparison, same conditions | +5 | YOLO11n-seg vs YOLO26n-seg (+ YOLO12n-seg / RF-DETR-Seg if time), same data/epochs/seeds/eval | Sun 06:00 |

## Your timeline

| Time | Ayoub |
|---|---|
| **Sat 19:00–20:15** | Repo skeleton, pinned env, `run_exp.py`, Kaggle notebook template, smoke-test 1 epoch |
| **20:15 — Gate 1** | Pick E (epochs) from the smoke-test speed |
| **20:15–23:00** | **Launch baseline seeds 0/1/2** + YOLO26n-seg seeds 0/1/2; eval pipeline (COCO JSON, mIoU, stats) |
| **23:00 — Gate 2** | Baseline val results; P2 table |
| **23:00–01:00** | Launch ablation rows (seed 0); **Submission #1** (baseline, format check) |
| **01:00 — Gate 3** | Pick the final recipe on **val**; launch final seeds 0–4 + missing ablation seeds |
| **01:00–04:00** | Statistics + per-class tables; **sleep 02:30–05:30** |
| **04:00–06:30** | (05:30) collect seeds, stats, choose final checkpoint on val |
| **06:30 — Freeze 1** | **Final model frozen** → test predictions → **Submission #2** |
| **06:30–08:30** | Generalization + tables |
| **08:30 — Freeze 2** | — |
| **09:00–12:00** | Deliverables zip draft (10:00), final (12:15); Submission #3 only if better (≤ 11:30) |
| **12:00–13:00** | **Upload everything**, verify the Drive copy opens |
| **13:00–16:00** | Pitch Q&A on results |

## Conventions

Conventions: every command runs from the repo root. `E` = epoch budget fixed at Gate 1. `SPLITS` = `train/valid/test` of **Roboflow v1** (§2.1) unless stated. Every run writes `results/<exp>_s<seed>.json`; nothing else counts as a result.

## Your tasks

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

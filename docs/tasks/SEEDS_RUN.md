# Extra seeds on a teammate GPU (P3 "3–5 seeds", 4 pts)

The laptop queue runs R0→R1→R2→R3 seed 0 (done ~06:30). It cannot also fit the extra seeds before the 06:45 freeze.
Run them on another GPU with **exactly the same budget**: 25 epochs, batch 16, imgsz 640.

| Who | Runs |
|---|---|
| Ayoub | `R0_baseline` seeds 1 and 2 |
| Rayen | `R2_fmcp` seeds 1 and 2 (needs step 3). R1 high-res masks lost 0.94 val mAP50-95 at seed 0, so the final candidate is R2 (copy-paste only), not R3 |

PowerShell, from the repo root (`git pull` first). Set `$D` to any folder with ~3 GB free.

```powershell
$D = "D:/datasets"
pip install ultralytics pycocotools
New-Item -ItemType Directory -Force "$D/rayen" | Out-Null
Copy-Item -Recurse "data/balanced_dataset" "$D/rayen/"
@"
path: $D/rayen/balanced_dataset/dataset_yolo_seg_5D
train: images/train
val: images/valid
test: images/test
names: {0: Cardboard, 1: Fabrics, 2: Glass, 3: Metal, 4: Other, 5: Plastic, 6: Wood}
"@ | Set-Content -Encoding utf8 "$D/rayen5d.yaml"
```

Step 3, only for R2 (rebuilds the same SAM 2.1 copy-paste set; seed 0 makes it identical to the laptop's, ~15 min):

```powershell
python fm/sam_copypaste.py --data "$D/rayen5d.yaml"
```

Run (one at a time on one GPU):

```powershell
python train/run_exp.py --exp R0_baseline --seed 1 --epochs 25 --data-root $D --project "$D/runs"
python train/run_exp.py --exp R0_baseline --seed 2 --epochs 25 --data-root $D --project "$D/runs"
```

(Rayen: same with `--exp R2_fmcp`.)

Each run writes `results/<exp>_s<seed>.json`. Send that JSON (small) to Wali or push it on a branch `results/<exp>_s<seed>`. The agent rebuilds the ablation table (mean ± std, t-test) as soon as the files are in `results/`.

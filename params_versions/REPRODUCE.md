# Reproduce one result

```powershell
python -m venv .venv; .venv\Scripts\pip install -r params_versions/versions.txt
```

Then follow `docs/tasks/SEEDS_RUN.md` (dataset yaml, SAM copy-paste set, `train/run_exp.py --exp <row> --seed <s> --epochs 25`).
Each run writes `results/<row>_s<seed>.json` with config, versions, git hash, GPU, wall time, val and test metrics.
`python agent/make_ablation.py` and `python report/make_p3p4.py` rebuild the tables and figures from those files.
Environment used: `params_versions/env.txt`.

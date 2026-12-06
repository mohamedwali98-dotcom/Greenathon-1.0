"""Build the submission folder + zip the spec (§7) asks for, from what is in the repo right now.

    python report/make_deliverables.py --team NomEquipe [--out deliverables]

Re-run it any time: missing items are listed (not faked) so the last run before upload shows what is left.
Also writes results/seeds_test.csv (one row per run on test, then mean/std per row with n >= 2).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIELDS = ["exp", "seed", "test_mask_map50_95", "test_coco_mask_map50_95", "test_miou", "val_mask_map50_95"]


def seeds_rows(results: Path) -> list[dict]:
    runs = []
    for p in sorted(Path(results).glob("*_s[0-9]*.json")):
        d = json.loads(p.read_text())
        m = d.get("metrics", {})
        runs.append({"exp": d["exp"], "seed": d["seed"], "test_mask_map50_95": m.get("mask_map50_95"),
                     "test_coco_mask_map50_95": m.get("coco_mask_map50_95"), "test_miou": m.get("miou"),
                     "val_mask_map50_95": m.get("val_mask_map50_95")})
    rows = list(runs)
    for exp in dict.fromkeys(r["exp"] for r in runs):
        group = [r for r in runs if r["exp"] == exp]
        if len(group) < 2:
            continue
        for stat, fn in (("mean", statistics.mean), ("std", statistics.stdev)):
            rows.append({"exp": exp, "seed": stat, **{k: fn([r[k] for r in group if r[k] is not None])
                                                      for k in FIELDS[2:]}})
    return rows


def write_seeds_csv(results: Path, out: Path):
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(seeds_rows(results))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--team", default="NomEquipe")
    ap.add_argument("--out", default=str(REPO / "deliverables"))
    a = ap.parse_args(argv)
    write_seeds_csv(REPO / "results", REPO / "results/seeds_test.csv")
    root = Path(a.out) / a.team
    shutil.rmtree(root, ignore_errors=True)
    items = {  # destination in the zip -> source in the repo
        f"{a.team}_predictions.json": "results/p4_final/TeamName_predictions.json",
        "model/final.pt": "deploy/models/final/best.pt",
        "model/final.onnx": "deploy/models/final/best.onnx",
        "model/final_fp16.tflite": "deploy/models/final/best_fp16.tflite",
        f"report/{a.team}_report.pdf": "report/REPORT.pdf",
        "params_versions": "params_versions",
        "agent/workflow_diagram.png": "figures/agent_workflow_diagram.png",
        "agent/n8n_canvas.png": "figures/agent_n8n_canvas.png",
        "agent/n8n_workflow.json": "agent/n8n_workflow.json",
        "results/seeds_test.csv": "results/seeds_test.csv",
        "results/p3_ablation.csv": "tables/p3_ablation_full.csv",
        "results/p3_per_class.csv": "tables/p3_per_class.csv",
        "results/p3_generalization.csv": "tables/p3_generalization.csv",
        "results/multiarch.csv": "results/multiarch.csv",
        "figures": "figures",
    }
    missing = []
    for dst, src in items.items():
        s, d = REPO / src, root / dst
        if not s.exists():
            missing.append(f"{dst}  <- {src}")
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if s.is_dir() else shutil.copy2)(s, d)
    # code snapshot: tracked files only, without the dataset and training outputs
    code = root / "code.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(code), "HEAD", "--", ".",
                    ":(exclude)data/balanced_dataset", ":(exclude)train/runs*", ":(exclude)runs*",
                    ":(exclude)Cad", ":(exclude)*.pt"], cwd=REPO, check=True)
    shutil.make_archive(str(root), "zip", root)
    print(f"wrote {root}.zip")
    print("MISSING:\n  " + "\n  ".join(missing) if missing else "nothing missing")


if __name__ == "__main__":
    main()

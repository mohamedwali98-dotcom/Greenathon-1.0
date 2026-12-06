"""Stand-in for train/run_exp.py in tests: writes <out>/<exp>_s<seed>.json, fails for exp=BAD."""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--exp")
ap.add_argument("--seed", type=int)
ap.add_argument("--out")
a = ap.parse_args()
if a.exp == "BAD":
    print("boom", file=sys.stderr)
    sys.exit(3)
value = {"R0_baseline": 0.80, "R1_nadir": 0.84}.get(a.exp, 0.5) + 0.01 * a.seed
Path(a.out, f"{a.exp}_s{a.seed}.json").write_text(json.dumps(
    {"exp": a.exp, "seed": a.seed, "params": {"epochs": 1}, "metrics": {"mask_map50_95": value}}))
print(f"trained {a.exp} seed {a.seed}")

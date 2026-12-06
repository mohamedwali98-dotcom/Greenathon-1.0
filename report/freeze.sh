#!/usr/bin/env bash
# 11:30 freeze: rebuild every table/figure from results/ and export the report PDF (fails if > 10 pages).
#   bash report/freeze.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="D:/Projects 2026/gs-train-venv/Scripts/python.exe"
DPY=".claude/worktrees/wali-deploy-6bda02/.venv/Scripts/python.exe"
TMP="$(mktemp -d)"
# ablation table + figure: deltas vs the 25-epoch baseline
"$PY" report/make_p3p4.py --baseline R0_baseline --final R4_fmcp_long
cp tables/p3_ablation_full.csv figures/p3_ablation.png "$TMP/"
# per-class: final model vs the equal-budget baseline
"$PY" report/make_p3p4.py --baseline R0_long --final R4_fmcp_long
cp "$TMP/p3_ablation_full.csv" tables/ && cp "$TMP/p3_ablation.png" figures/
# Pareto from the real phone CSVs (skipped until energy_phone.csv exists)
if [ -f results/energy_phone.csv ]; then "$DPY" deploy/phone_pareto.py; else echo "Pareto skipped: no results/energy_phone.csv"; fi
"$PY" report/build_report.py --team CoFoSegGuard

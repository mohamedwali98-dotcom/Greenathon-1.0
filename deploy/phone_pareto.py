"""Real Pareto front of the final model on the phone: one point per precision x delegate (P5/P6).

    python deploy/phone_pareto.py      # after quant_loss.py, phone_bench.py (each variant) and phone_power.py --energy-fps

Accuracy = val mask mAP50-95 of that exact file (results/quant_loss.csv), latency = p50 from results/bench_phone.csv
(benchmark_model mean when no per-run log gave p50), energy = load W / FPS from results/energy_phone.csv
(USB meter row if present, else phone battery). One power measurement is applied to every variant: the J/image
of variants other than the one measured are estimates, as the figure caption must say.
Uses agent/pareto.py's front and plot. -> results/pareto.csv, figures/pareto.png
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "agent"))


def _rows(p: Path) -> list[dict]:
    if not p.exists():
        raise SystemExit(f"missing {p}: run the phone step that writes it first")
    return list(csv.DictReader(open(p, encoding="utf-8")))


def points(quant, bench, energy) -> list[dict]:
    # accuracy per model file: quant_loss writes predictions to .../<file stem>_<split>/predictions.json
    acc = {Path(q["pred_json"].replace("\\", "/")).parent.name.rsplit("_", 1)[0]: round(100 * float(q["mask_map50_95"]), 2)
           for q in quant}
    e = next((r for r in energy if r.get("source") == "usb_meter"), energy[0])
    out = []
    for b in bench:
        stem = Path(b["model"]).stem
        if stem not in acc:  # e.g. the full-integer INT8 file: no accuracy measured, never paired with another file's
            continue
        fps = float(b["fps"])
        out.append({"exp": "R4_fmcp_long", "variant": f"{stem.replace('best_', '')}_{b['delegate']}", "acc": acc[stem],
                    "p50_ms": float(b["p50_ms"] or b["mean_ms"]), "p95_ms": b.get("p95_ms", ""), "fps": fps,
                    "J_per_img": float(e["load_w"]) / fps, "fps_per_W": fps / float(e["load_w"])})
    return out


def main():
    from pareto import COLUMNS, pareto_mask, plot

    res = REPO / "results"
    pts = points(_rows(res / "quant_loss.csv"), _rows(res / "bench_phone.csv"), _rows(res / "energy_phone.csv"))
    for p, keep in zip(pts, pareto_mask([p["acc"] for p in pts], [p["p50_ms"] for p in pts], [p["J_per_img"] for p in pts])):
        p["pareto"] = bool(keep)
    with open(res / "pareto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({k: p.get(k, "") for k in COLUMNS} for p in pts)
    plot(pts, REPO / "figures" / "pareto.png")
    print(res / "pareto.csv", REPO / "figures" / "pareto.png")


if __name__ == "__main__":
    main()

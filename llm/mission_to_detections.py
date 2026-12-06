"""Drone survey (mission.json from the dashboard / sim) -> LLM report input -> example PDF.

    python -m llm.mission_to_detections --mission dashboard/web/data/mission.json

The mission holds the de-duplicated litter map of one simulated flight (final model on the virtual beach).
The beach is cut into a 4 x 2 grid: row S (shore, south half, assumed to face the water at the south edge)
and row D (dune, north half), columns 1..4 west to east. Object area = nearest ground-truth object within
1.5 m (side^2), else the median of its class. Writes detections.csv, a config with the
grid zones, runs llm.report and prints the markdown to PDF, all in results/llm_mission/.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

import yaml

HERE = Path(__file__).parent
REPO = HERE.parent
LAT0, LON0 = 35.24100, 11.14150  # sim/make_world.py GCP
EARTH_R = 6378137.0
COLS, MATCH_R = 4, 1.5


def zone_of(e: float, n: float, w: float, h: float) -> str:
    col = min(int(e / (w / COLS)), COLS - 1) + 1
    return ("S" if -n >= h / 2 else "D") + str(col)


def zone_config(w: float, h: float) -> dict:
    area = round(w / COLS * h / 2, 2)
    return {f"{row}{c}": {"area_m2": area, "dist_to_water_m": round(h / 4 if row == "S" else 3 * h / 4, 2)}
            for row in "SD" for c in range(1, COLS + 1)}


def to_records(mission: dict, start: str) -> list[dict]:
    w, h, classes = mission["world"]["w"], mission["world"]["h"], mission["world"]["classes"]
    gt = mission["gt"]
    med = {c: statistics.median(o["size_m"] ** 2 for o in gt if o["cls"] == c) for c in {o["cls"] for o in gt}}
    recs = []
    for i, p in enumerate(mission["map"]):
        near = min(gt, key=lambda o: math.hypot(o["e"] - p["e"], o["n"] - p["n"]), default=None)
        if near and math.hypot(near["e"] - p["e"], near["n"] - p["n"]) <= MATCH_R:
            area = near["size_m"] ** 2
        else:
            area = med.get(p["cls"], 0.0)
        lat = LAT0 + math.degrees(p["n"] / EARTH_R)
        lon = LON0 + math.degrees(p["e"] / (EARTH_R * math.cos(math.radians(LAT0))))
        recs.append({"flight_id": mission["run"], "timestamp": start, "frame": i, "zone": zone_of(p["e"], p["n"], w, h),
                     "class": classes[p["cls"]], "confidence": p["score"], "lat": round(lat, 7), "lon": round(lon, 7),
                     "area_m2": round(area, 4)})
    return recs


def md_to_pdf(md_path: Path, pdf_path: Path) -> None:
    import shutil
    import subprocess

    import markdown
    from report.make_pdf import BROWSERS, CSS
    html = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables"])
    page = pdf_path.with_suffix(".html")
    page.write_text(f"<!DOCTYPE html><meta charset='utf-8'><style>{CSS}</style>{html}", encoding="utf-8")
    browser = next(b for b in BROWSERS if Path(b).exists() or shutil.which(b))
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path.resolve()}", page.resolve().as_uri()], check=True, capture_output=True)
    page.unlink()


def main(argv=None) -> int:
    import json

    from llm import report
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mission", default=str(REPO / "dashboard/web/data/mission.json"))
    ap.add_argument("--start", default="2026-12-06T09:00:00", help="flight start time (ISO-8601)")
    ap.add_argument("--out", default=str(REPO / "results/llm_mission/llm_report.md"))
    a = ap.parse_args(argv)
    mission = json.loads(Path(a.mission).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path, cfg_path = out.parent / "detections.csv", out.parent / "config.yaml"
    recs = to_records(mission, a.start)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(recs[0]))
        wr.writeheader()
        wr.writerows(recs)
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    cfg["zones"] = zone_config(mission["world"]["w"], mission["world"]["h"])
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    rc = report.main(["--detections", str(csv_path), "--config", str(cfg_path), "--out", str(out)])
    try:
        md_to_pdf(out, out.with_suffix(".pdf"))
        print(f"wrote {out.with_suffix('.pdf')}")
    except ImportError as e:  # the llm venv has no markdown/pypdf: print with the project Python
        print(f"PDF skipped ({e}); run: py -3.12 -c \"from pathlib import Path; from llm.mission_to_detections "
              f"import md_to_pdf; md_to_pdf(Path(r'{out}'), Path(r'{out.with_suffix('.pdf')}'))\"")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

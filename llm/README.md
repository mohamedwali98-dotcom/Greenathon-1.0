# llm/

**Owner:** Wali (M3)

Local LLM (qwen3:4b via Ollama) litter report: drone detections -> statistics + cleaning priority -> RAG over a local vector DB -> report (task M3.12). Everything runs on the laptop; no cloud API.

```
detections (CSV / JSON / COCO+GPS)
   -> ingest.py    validate, normalise to one record per object
   -> priority.py  per-zone stats, change vs previous flight, priority score   (pure Python)
   -> vdb.py       embed knowledge base (kb/) + zone summaries -> Chroma in llm/.vdb/
   -> report.py    per zone: retrieve context -> qwen3:4b writes prose -> number guard
                   -> results/llm_report.md  (tables are rendered by Python, never by the LLM)
```

## Setup

```powershell
py -3.12 -m venv llm/.venv
llm/.venv/Scripts/python -m pip install -r llm/requirements.txt
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

## Run

```powershell
llm/.venv/Scripts/python -m llm.report --detections llm/tests/data/detections.csv --out results/llm_report.md
```

Options: `--config llm/config.yaml`, `--flight F2` (default: latest flight), `--images <gps.csv>` and `--categories <id_to_name.json>` for COCO input, `--model qwen3:4b`, `--embed-model nomic-embed-text`, `--vdb llm/.vdb`, `--no-llm` (stats + priority only).
Also writes `results/llm_priority.csv` (the ranked zone table). Exit code 0 = full report; 2 = the LLM step failed or its text was rejected by the number guard, and the stats-only report was written instead (the M3.12 cut line).

## Input contract (one record per detected object)

| field | type | required | meaning |
|---|---|---|---|
| `flight_id` | str | yes | one survey flight; the latest flight (by its first timestamp) is reported, the one before it is the comparison |
| `timestamp` | ISO-8601 | yes | capture time, e.g. `2026-12-05T09:00:00` |
| `frame` | int | yes | image / frame index |
| `zone` | str | yes | survey zone id (e.g. a grid cell `Z1`) |
| `class` | str | yes | one of `Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood` (case-insensitive; `Cardboar` and `Fabric` (sim/ spelling) accepted) |
| `confidence` | float 0..1 | yes | detector score |
| `lat`, `lon` | float | yes | WGS84 of the object (mask centroid) |
| `area_m2` | float | one of | mask area on the ground |
| `area_px` + `gsd_cm_px` | int, float | one of | mask pixels and ground sampling distance; `area_m2 = area_px * gsd_cm_px² / 1e4` |
| `dist_to_water_m` | float | no | distance to the water line (used if the zone has none in `config.yaml`) |

- **CSV:** header row with the field names above (extra columns ignored).
- **JSON:** `{"detections": [ {...}, ... ]}` or a bare list of the same objects.
- **COCO predictions:** a list of `{"image_id", "category_id", "score", "area" | "bbox"}` (area in px; bbox `w*h` if no area) plus `--images` CSV with `image_id, flight_id, timestamp, zone, lat, lon, gsd_cm_px[, dist_to_water_m]`. Category ids follow the Roboflow v1 export: `1..7` = the class list above in that order, `0` (empty parent) is rejected. Use `--categories` (`{"1": "Cardboard", ...}`) for another mapping.
- Rows that fail validation are skipped and listed with a reason; a file with no valid row is an error.

## Priority score

Per zone, for the reported flight, after dropping detections below `min_confidence`:

```
density[c]  = count of class c / zone area m2 * 100            (items per 100 m2)
area[c]     = summed mask area of class c (m2)
proximity   = 1 + exp(-dist_to_water_m / water_scale_m)         (2 at the water line, -> 1 inland; 1 if unknown)
score       = proximity * sum_c hazard_weight[c] * density[c] * area[c]
score_norm  = 100 * score / max score
```

Ranking is by score descending, then zone id ascending, so the same input always gives the same order. All weights and zone areas/distances live in `config.yaml` (commented there); the hazard reasoning per class is in `kb/classes.md`.

## Number guard

The LLM only writes prose (summary, per-zone reasons and recommended action). Every number it writes must equal a computed statistic at the precision it was written (`3.1` matches 3.14, `3.2` does not), a rank, a number inside a zone/flight id, or the SDG numbers 14/15. A failing text is retried once with the offending numbers named; if it fails again, the report ships with the tables only and a note.

## Tests

```powershell
llm/.venv/Scripts/python -m pytest -c llm/pytest.ini llm/tests  # unit tests, no Ollama needed
llm/.venv/Scripts/python -m pytest -c llm/pytest.ini llm/tests -m integration   # real end-to-end run on the fixture
```

## Pointing it at the real `sim/` output

`results/sim_mission.csv` and `results/sim_zone_density.csv` (from `sim/run_demo.py`) are **aggregates**: one row per run or per zone/class. This pipeline needs **one row per de-duplicated object**, so `sim/` has to write one more file. `sim/litter_map.py` already has everything except area and frame:

1. After `dedupe(georeference(log, world))` in `sim/run_demo.py`, write `results/sim_detections.csv` with the columns of the contract above:
   - `flight_id` = run name (e.g. `alt5m_x1`); use a different id per survey date so the change column works,
   - `timestamp` = mission start time + `t` of the best view (ISO-8601), `frame` = frame index of the best view,
   - `zone` = the zone index that `zone_density` assigns, as text (e.g. `Z0`), `class` = `world.classes[cls]` (`Fabric` is accepted),
   - `confidence` = cluster `score`, `lat`/`lon` = cluster centre via `local_to_wgs84(e, n, lat0, lon0)`,
   - area: `area_px` + `gsd_cm_px` from the mask (or the mock detector's box), else the ground-truth object's area,
   - `dist_to_water_m`: distance from the cluster to the water line of the virtual beach, if the world has one.
2. Put the sim's zone sizes and water distances in `llm/config.yaml` under `zones:` (replace the fixture `Z1..Z3`). Zones missing there use `default_zone_area_m2` and the per-record distance.
3. Run:
   ```powershell
   llm/.venv/Scripts/python -m llm.report --detections results/sim_detections.csv --out results/llm_report.md
   ```
   For a single run inside a multi-run file pass `--flight alt5m_x1`.

Real flights: export the model's COCO predictions (`eval/` / `deploy/` output) and a per-image GPS CSV from the drone log, then `--detections preds.json --images images_gps.csv`.

## Notes

- `qwen3:4b` on Ollama is the thinking model: `llm/ollama.py` sends `think: true` so Ollama returns the reasoning in a separate field, which is dropped. With `think: false` the reasoning leaks into the answer. Temperature 0 and seed 0 make reruns give the same text.
- End-to-end on the fixture takes about 1.5 min on this laptop (4 LLM calls).

## Example report from a drone survey (PDF)

```powershell
llm/.venv/Scripts/python -m llm.mission_to_detections --mission dashboard/web/data/mission.json
```
Takes the litter map of the simulated survey flown with the final model (`alt5m_x1`, 302 de-duplicated objects), cuts the 51.2 x 25.6 m beach into a 4 x 2 grid (row S = shore half, assumed to face the water at the south edge; row D = dune half), runs `llm.report` and prints it to `results/llm_mission/llm_report.pdf` (plus `detections.csv`, `config.yaml`, `llm_priority.csv`, `llm_report.md`). Object area = nearest ground-truth object within 1.5 m, else the median of its class. One flight only, so the change column is n/a. If the llm venv lacks `markdown`, the script prints the one-line `py -3.12` command for the PDF step.

## Figures for the report

```powershell
llm/.venv/Scripts/python -m llm.make_figures --detections llm/tests/data/detections.csv --report results/llm_report.md
```
Writes `figures/llm_*.png` and `figures/llm_CAPTIONS.md` (caption + command per image). Run `llm.report` first; the figures read its output and recompute the stats, with no LLM call.

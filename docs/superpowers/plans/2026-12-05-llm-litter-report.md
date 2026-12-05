# M3.12 Local LLM Litter Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the drone's per-object litter detections into a ranked, actionable cleanup report (`results/llm_report.md`) written by a local `qwen3:4b`, where every number comes from Python.

**Architecture:** `ingest.py` normalises CSV / JSON / COCO+GPS into `Detection` records. `priority.py` (pure Python) computes per-zone stats, flight-to-flight change and a deterministic priority score. `vdb.py` embeds a cited knowledge base (`llm/kb/`) plus zone summaries into a persistent Chroma store via Ollama embeddings. `report.py` retrieves context per zone, asks `qwen3:4b` for prose only (summary, reasons, actions), runs a number guard, and renders the tables itself. If the LLM fails or the guard rejects twice, the stats + priority table ship alone (cut line from the task).

**Tech Stack:** Python 3.12 venv (`llm/.venv`), `requests`, `PyYAML`, `chromadb`, `pytest`; Ollama on `localhost:11434` (`qwen3:4b`, `nomic-embed-text`).

**Spec:** `docs/tasks/M3_WALI.md` § M3.12 + the session brief (no separate design doc; design decisions are recorded below).

## Design decisions (settled in brainstorming, my calls)

- **Approaches considered.** (a) LLM writes the whole report incl. tables, guard checks numbers; (b) LLM writes prose only, Python renders every table, guard checks the prose; (c) no LLM tables or prose, template only. Picked **(b)**: tables can never be wrong, the guard surface is small, and the cut line (c) falls out for free.
- **Record contract** (documented in `llm/README.md`): `flight_id, timestamp (ISO-8601), frame, zone, class, confidence, lat, lon` required; area as `area_m2` or `area_px` + `gsd_cm_px`; optional `dist_to_water_m`. Classes: the dataset's 7 (`Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood`), case-insensitive, `Cardboar` accepted as alias.
- **COCO input:** predictions list (`image_id, category_id, score, area|bbox`) + an image-metadata CSV (`image_id, flight_id, timestamp, zone, lat, lon, gsd_cm_px[, dist_to_water_m]`). Category ids 1..7 in Roboflow order above (0 = ghost parent, rejected); `--categories` JSON overrides.
- **Invalid rows** are skipped and counted with a reason (not fatal); a file with zero valid rows is fatal.
- **Config** `llm/config.yaml`: `min_confidence`, `hazard_weights` per class, `water_scale_m`, `default_zone_area_m2`, `zones: {id: {area_m2, dist_to_water_m}}`.
- **Formula** per zone (current flight only):
  `density_c = n_c / zone_area_m2 * 100` (items per 100 m²), `area_c` = summed mask area m²,
  `proximity = 1 + exp(-d / water_scale_m)` (in (1, 2]; d = zone `dist_to_water_m`, else median of record values, else proximity = 1),
  `score = proximity * Σ_c w_c * density_c * area_c`. `score_norm = 100 * score / max(score)`. Ranking: score desc, then zone id asc.
- **Flights:** current = flight with the latest timestamp (or `--flight`); previous = the one before it. Change = count delta per zone (absent → no change column value "n/a").
- **Guard:** numbers in LLM prose must match an allowed value (all computed stats, ranks 1..N, numbers inside zone / flight ids, SDG 14 and 15) at the precision written; `%` stripped. Thinking: `"think": false` + strip `<think>…</think>`.
- **Failure:** guard rejects → one retry with the offending numbers named → stats-only report with a visible note, exit code 2.

## Global Constraints

- Edit only `llm/` and this plan; outside them only `results/llm_*.md|csv`.
- Python 3.12 venv in `llm/.venv`; deps pinned in `llm/requirements.txt`; `llm/.venv/` and `llm/.vdb/` git-ignored by `llm/.gitignore`.
- Unit tests never contact Ollama (mock `llm.ollama`); one `@pytest.mark.integration` end-to-end test, skipped unless `-m integration`.
- Commits as repo-local identity, no Claude co-author or "Generated with" lines; no push, no merge.

## Review Focus

- Zone with detections only in the previous flight → appears with count 0 and negative change, score 0 (test in Task 2).
- All detections below `min_confidence` → fatal "no valid detections" error, not an empty report (Task 1/2).
- LLM writes a number with different rounding (e.g. `3.1` for 3.14) → accepted; `3.2` → rejected (Task 4).
- Two zones with equal score → order by zone id, stable across runs (Task 2).
- Ollama not running → stats-only report + clear message, exit 2, no traceback (Task 4).

---

### Task 1: Ingest + contract

**Files:** Create `llm/__init__.py`, `llm/ingest.py`, `llm/README.md` (contract), `llm/requirements.txt`, `llm/.gitignore`, `llm/pytest.ini`, `llm/tests/test_ingest.py`, `llm/tests/data/detections.csv` (2 flights, 3 zones, mixed classes, 1 bad row), `llm/tests/data/detections.json`, `llm/tests/data/coco_preds.json`, `llm/tests/data/coco_images.csv`.

**Interfaces — Produces:** `Detection` dataclass (`flight_id, timestamp: datetime, frame, zone, cls, confidence, lat, lon, area_m2, dist_to_water_m: float|None`); `load_detections(path, images=None, categories=None) -> IngestResult(detections: list[Detection], skipped: list[tuple[int,str]])`; `CLASSES`.

- [ ] Tests: CSV fixture loads N valid + 1 skipped with reason; JSON gives identical records to CSV; `area_px=10000, gsd_cm_px=0.5` → `area_m2 == 0.25`; `Cardboar` → `Cardboard`; unknown class skipped; COCO + images CSV yields records with joined GPS/zone; COCO `category_id=0` skipped; empty valid set raises `ValueError`.
- [ ] Run, see fail; implement; run, see pass; commit.

### Task 2: Statistics + priority

**Files:** Create `llm/priority.py`, `llm/config.yaml`, `llm/tests/test_priority.py`.

**Interfaces — Consumes:** `Detection`. **Produces:** `load_config(path) -> dict`; `compute(detections, config, flight=None) -> Stats` with `Stats.current_flight, previous_flight, zones: list[ZoneStats]` (ranked), `ZoneStats(zone, rank, count, by_class: dict[cls, ClassStats(count, density, area_m2)], area_m2, zone_area_m2, proximity, score, score_norm, change: int|None)`; `stats_numbers(stats) -> set[float]`.

- [ ] Tests (hand-computed): 2 Plastic (0.1 m² each) in 100 m² zone at d=0, w=1 → density 2, area 0.2, proximity 2, score 0.8; min_confidence filter; previous-flight-only zone → count 0, change negative, score 0; tie → zone id order; repeated `compute` gives identical output.
- [ ] Fail → implement → pass → commit.

### Task 3: Knowledge base + vector store

**Files:** Create `llm/ollama.py`, `llm/vdb.py`, `llm/kb/classes.md`, `llm/kb/cleanup.md`, `llm/kb/sdg.md`, `llm/tests/test_vdb.py`.

**Interfaces — Produces:** `ollama.embed(texts: list[str], model) -> list[list[float]]`, `ollama.chat(messages, model, think=False) -> str` (POST `/api/embed`, `/api/chat`, `stream: false`); `vdb.kb_chunks(kb_dir) -> list[(id, text, source_file)]` (split on `## `); `vdb.zone_doc(zs, stats) -> str`; `vdb.build(stats, kb_dir, path, embed=ollama.embed) -> Store`; `Store.query(text, k=4) -> list[str]`.

- [ ] Tests (fake embed = bag-of-words hash vector, tmp_path store): chunks carry their headings; build then query "glass shards" returns the Glass chunk first; rebuilding does not duplicate ids.
- [ ] Fail → implement → pass → commit.

### Task 4: Guard, report, CLI, integration run

**Files:** Create `llm/guard.py`, `llm/report.py`, `llm/__main__`-less CLI via `python -m llm.report`, `llm/tests/test_guard.py`, `llm/tests/test_report.py`, `llm/tests/test_integration.py`.

**Interfaces — Produces:** `guard.check(text, allowed: set[float]) -> list[str]` (offending tokens); `report.strip_thinking(s)`; `report.build_report(stats, store, chat=ollama.chat) -> (markdown, ok: bool)`; `report.main(argv) -> int`.

- [ ] Guard tests: `"3.1"` vs {3.14} ok, `"3.2"` not; `"45%"` vs {45.0} ok; zone id digits allowed; empty text ok.
- [ ] Report tests (mocked chat): good prose → report has summary, stats table, ranked table, ok; prose with invented `999` twice → stats-only report with guard note, ok False; chat raises `ConnectionError` → stats-only; `<think>x</think>` stripped.
- [ ] Integration test (`-m integration`): real Ollama, fixture → `results/llm_report.md` exists, guard ok.
- [ ] `ollama pull qwen3:4b nomic-embed-text`; run unit tests, run integration once; commit; hand-over note.

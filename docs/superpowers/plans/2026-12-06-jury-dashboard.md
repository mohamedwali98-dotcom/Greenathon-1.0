# Jury Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An offline, 5-page ground-station dashboard (SKYFORGE look) for the live jury demo: mission replay map, live R4_final inference, telemetry, models, mission report.

**Architecture:** `dashboard/build_data.py` precomputes `web/data/mission.json` (sim survey at 5 m via `sim/` functions), `web/data/results.json` (all results CSV/JSON) and `web/data/world.jpg` (beach mosaic). `dashboard/server.py` (stdlib `http.server`) serves `web/` and runs ultralytics inference on `/api/infer`. The front end is plain HTML/CSS/JS with Leaflet (`L.CRS.Simple`, local metres) and hand-drawn SVG charts.

**Tech Stack:** Python 3 stdlib, ultralytics 8.4.227, numpy, opencv; vanilla JS (ES modules), Leaflet + leaflet-heat (vendored).

**Spec:** `docs/superpowers/specs/2026-12-06-jury-dashboard-design.md`

## Global Constraints

- Offline: no CDN, no tiles, no API keys. Vendor files copied from `D:/Projects 2026/Dronathon 3.0/ground/web/vendor/`.
- No npm, no build step. Port **8090** (`DASH_PORT` env overrides).
- English UI. Dark only. Palette: bg `#0b1016`, panel `#121a23`, line `#223042`, drone `#22d3ee`, base `#22c55e`.
- Class colors (fixed everywhere): Cardboard `#d4a373`, Fabrics `#c77dff`, Glass `#4cc9f0`, Metal `#adb5bd`, Other `#f4a261`, Plastic `#ef476f`, Wood `#8ac926`.
- Class names come from `world.classes` / COCO, normalized with `sim/litter_map.match_label` (COCO says `Cardboar`).
- Every number shown comes from `results.json`, `mission.json` or `/api/infer`. Estimated/mock values carry an `ESTIMATED` tag, measured ones `MEASURED`.
- Must look right at 1366×768 and full-screen 1920×1080.

## Review Focus

1. Image name with `../` or an unknown name sent to `/api/infer` or `/img/` → 400/404, never a file outside the test dir. (Task 2 test)
2. Upload that isn't an image (bad base64, a text file) → 400 `{"error": ...}`, server keeps running. (Task 2 test)
3. Scrubbing the timeline backwards → map state rebuilt from `t`, no leftover markers. (Task 4: `stateAt(t)` is pure; checked in the browser)
4. COCO annotation with empty `segmentation` → GT falls back to the bbox rectangle. (Task 2 test)
5. First inference after start is slow → models are warmed at server start; `/api/health` reports `ready`. (Task 2 test)

---

### Task 1: Data builder

**Files:**
- Create: `dashboard/__init__.py` (empty), `dashboard/build_data.py`
- Test: `dashboard/tests/test_build_data.py`, `dashboard/tests/conftest.py` (adds repo root and `sim/` to `sys.path`)

**Interfaces:**
- Produces `build_results(results_dir: Path) -> dict` keys: `bench_phone, sim_mission, sim_zone_density, llm_priority, gazebo_metrics, multiarch, seeds_test, quant_loss, model_complexity, model_complexity_rayen_f1` (list of row dicts, numeric strings → float) plus `runs: {stem: json}` for `R*_s0.json`, and `int8_full_check`.
- Produces `build_mission(world, cfg, detector, radius=1.5) -> dict`:
  `{run, detector, world:{w,h,classes,image:"data/world.jpg"}, frames:[{t,e,n,alt,yaw,dets:[{cls,score,e,n}]}], map:[{cls,e,n,score,n_views}], gt:[{id,cls,e,n,size_m}], match:{tp,fp,fn,precision,recall}, survey:{...survey_metrics}}`.
  Frame `e,n,alt,yaw` = `tel_pose`; det `e,n` from `georeference`. Map coordinates: world rect `(0,-h,w,0)`; Leaflet uses `[n, e]`.
- CLI: `python dashboard/build_data.py [--images DIR --coco JSON --detector ultralytics --weights PATH] [--alt 5] [--seed 0]`, defaults to the real test set + `deploy/models/R4_final/best.pt`; falls back to `--detector mock` with `--mock`. Writes `dashboard/web/data/{mission.json,results.json,world.jpg}`.

- [ ] **Step 1: Write failing tests**
  - `test_build_results_has_all_tables`: on the real `results/` dir, every key above present, `results["bench_phone"][0]["fps"]` is a float, `"R4_fmcp_long_s0" in results["runs"]`.
  - `test_build_mission_shape_mock`: synthetic world (`write_synthetic_dataset` + `build_world`, 8 tiles), `GroundTruthDetector`, `MissionConfig(alt=5, seed=0)` → `frames` non-empty and sorted by `t`, every det `cls` in `range(len(classes))`, `0 <= match["recall"] <= 1`, `json.dumps(mission)` works.
- [ ] **Step 2:** `pytest dashboard/tests/test_build_data.py -v` → FAIL (module missing).
- [ ] **Step 3:** Implement `build_results`, `build_mission`, `main()`; `world.jpg` = `world.raster` saved with `cv2.imwrite` at quality 85, downscaled so the long side is ≤ 4096 px.
- [ ] **Step 4:** Tests PASS. Then run `python dashboard/build_data.py` (real model, in the background if slow) and check that the printed TP/FP/FN for alt 5 are close to the `alt5m_x1` row in `sim_mission.csv`. If the real run takes more than 10 min, use `--mock` and note it in `mission.json.detector`.
- [ ] **Step 5:** Commit `dashboard/build_data.py dashboard/tests dashboard/web/data`.

### Task 2: Server

**Files:**
- Create: `dashboard/server.py`, `dashboard/infer.py`
- Test: `dashboard/tests/test_server.py`

**Interfaces:**
- `infer.py`: `MODELS = {"R4_final": "deploy/models/R4_final/best.pt", "rayen_f1": "deploy/models/rayen_f1/best.pt"}`; `class Infer: load(names) ; run(img: np.ndarray, model: str) -> dict` returning `{model, ms, w, h, dets:[{cls:int, name, conf, poly:[[x,y],...]}]}` (conf ≥ 0.10, `imgsz=640`, `device="cpu"`, polygons from `r.masks.xy`, coords in original pixels). `gt_for(name: str) -> list[{cls,name,poly}]` from the test COCO; empty segmentation → bbox rectangle.
- `server.py`: `make_server(port: int, infer: Infer) -> ThreadingHTTPServer`. Routes:
  - `GET /` and static files under `dashboard/web/`
  - `GET /api/health` → `{"ready": bool, "models": [...]}`
  - `GET /api/images` → `[{"name","url":"/img/<name>"}]` (test-set jpgs, sorted)
  - `GET /img/<name>` → jpeg; name must be in the image list, else 404
  - `POST /api/infer` body `{"image": name}` or `{"upload": "data:image/...;base64,..."}`, plus `"model"` → infer result + `"gt"` (only for `image`). Unknown model/image or undecodable upload → 400 `{"error"}`. Body > 15 MB → 413.
  - Models load in a background thread at start; `/api/infer` before ready waits for it.

- [ ] **Step 1: Write failing tests** (start `make_server(0, ...)` in a thread, hit it with `urllib`):
  - `test_health_ready`: poll `/api/health` until `ready` (≤ 60 s).
  - `test_infer_test_image`: first name from `/api/images` → 200, `ms > 0`, `w == h == 640`, each det `0 <= cls < 7`, `len(gt) > 0`.
  - `test_traversal_rejected`: `/img/..%2F..%2FREADME.md` → 404; infer `{"image": "../README.md"}` → 400.
  - `test_bad_upload`: `{"upload": "data:image/png;base64,AAAA"}` → 400 with `error`.
  - `test_gt_bbox_fallback`: `gt_for` on an annotation with `segmentation: []` returns a 4-point polygon (unit test on the helper with a fake COCO dict).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. `python dashboard/server.py` prints `http://127.0.0.1:8090`.
- [ ] **Step 4:** Tests PASS.
- [ ] **Step 5:** Commit.

### Task 3: App shell, store, charts

**Files:**
- Create: `dashboard/web/index.html`, `style.css`, `js/app.js`, `js/store.js`, `js/charts.js`, `js/colors.js`, `vendor/` (copied Leaflet files)

**Interfaces:**
- `colors.js`: `export const CLASS_COLORS` (Global Constraints order), `export const C` (palette).
- `store.js`: `export async function loadData() -> {mission, results}`; `export const clock = {t, speed, playing, duration, play(), pause(), seek(t), setSpeed(x), on(fn)}` driven by `requestAnimationFrame`; `export function stateAt(mission, t) -> {frameIdx, pose, trail:[[n,e]], dets:[...frames.dets with frame.t <= t], coveredCells:Set, done:bool}` (pure; coverage = 2 m grid cells under each passed frame's footprint `survey` size).
- `charts.js`: `bar(el, rows, {x, y, color, fmt})`, `line(el, series:[{name, pts:[[x,y]], color}], {xLabel, yLabel})`, `scatter(el, pts:[{x,y,label,color}], {xLabel,yLabel})`, all SVG, return nothing.
- `app.js`: hash router `#map | #infer | #telemetry | #models | #report`, sidebar with active state, top bar (phase chip `SURVEY`/`DONE`, mission clock, frames, detections, coverage %), each page module exports `mount(el, ctx)` and optional `tick(state)`.

- [ ] **Step 1:** Build shell; empty page modules that render their title.
- [ ] **Step 2:** Verify in the browser: all 5 routes switch, no console errors, layout ok at 1366 px.
- [ ] **Step 3:** Commit.

### Task 4: Mission map page (`js/map.js`)

- Leaflet `CRS.Simple`, `imageOverlay(world.jpg, [[-h,0],[0,w]])`, scale bar, north arrow; layers (toggle panel): planned path (all frame poses, dashed), trail, drone marker rotated by `yaw`, coverage cells, detections (circle markers in class color, tooltip class/score/t), GT (hollow), "follow drone".
- Bottom timeline: play/pause, 1×/2×/5×/10×, scrubber, event ticks at frames with detections.
- Each tick redraws from `stateAt(mission, t)` (Review Focus 3).
- [ ] Verify in the browser: play to end, scrub back to 0 → map empty again; detection count at end equals `mission.frames` det total. Commit.

### Task 5: Live inference page (`js/infer.js`)

- Thumbnail gallery from `/api/images` (lazy-loaded), drop zone + file picker (upload as data URL), model segmented control (R4_final / rayen_f1), confidence slider (default 0.25, filters client-side), side-by-side canvases: prediction polygons (class color, 40 % fill, label `name conf`) and GT; stat strip: ms, #dets, model; error banner on 400.
- [ ] Verify: run 3 test images on both models, upload one non-test jpg (no GT panel), upload a .txt → error banner. Commit.

### Task 6: Telemetry and Models pages (`js/telemetry.js`, `js/models.js`)

- Telemetry cards: replay altitude + speed sparklines from frames; survey card (`fps_needed`, `fps_achieved`, `rt_margin`, `J_per_img`, `J_per_m2` from `sim_mission` row `alt5m_x1`, tagged ESTIMATED where `watts_source == "given"`); Gazebo card (`gazebo_metrics`: xtrack RMS, alt in band %, battery used %, endurance, still air vs wind 4 m/s); phone card (`bench_phone`: model × delegate table, fps bar chart, MEASURED).
- Models: pipeline diagram (SAM 2 / DINOv2 / OWLv2 teachers → pseudo-labels + FM copy-paste → YOLO11n-seg student → fp16/int8 tflite → phone), R0–R4 table from `runs`, seed spread from `seeds_test`, `multiarch` table, `quant_loss` table, accuracy–latency scatter (test mask mAP50-95 vs phone ms where available).
- [ ] Verify every card renders with values that match the CSVs (spot-check 3 numbers). Commit.

### Task 7: Mission report page (`js/report.js`)

- Banner "Mission complete" when `clock` reached the end (page always openable).
- Litter map (same CRS) with view selector: Labelled / Heatmap (leaflet-heat) / Zones (4 zones along East shaded by predicted density); class filter chips; GT overlay toggle with TP/FP/FN from `mission.match`.
- Tables/charts: per-class GT vs predicted counts (`sim_mission` alt5m row), altitude comparison 3/5/7/10 m (precision, recall, J/m²), zone density (`sim_zone_density`, run `alt5m_x1`), cleanup priority (`llm_priority`).
- Export detections as JSON/CSV (client-side Blob download).
- [ ] Verify in the browser; commit.

### Task 8: Final check

- [ ] `pytest dashboard/tests -v` all pass.
- [ ] Fresh `python dashboard/server.py`, click through all 5 pages at 1366×768 and 1920×1080, console clean; screenshots saved to `figures/dashboard_*.png` with `figures/dashboard_CAPTIONS.md`.
- [ ] Add a `dashboard/README.md` (one command to run, how to rebuild data). Commit.

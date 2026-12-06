# Jury dashboard (SKYFORGE UI ported to Coastal-FoundationSeg) — design

Date: 2026-12-06 · Status: draft, awaiting approval

## Intent

A ground-station dashboard for the **live jury demo** during the 15-minute slot. It takes the look and
structure of the Dronathon 3.0 "SKYFORGE Ground Station" (dark mission-control style, left sidebar,
multi-page) and changes the content to our problem: a UAV surveys a beach, and our segmentation models
find and map coastal litter in 7 classes (Cardboard, Fabrics, Glass, Metal, Other, Plastic, Wood).

The models must be visible and live: the jury sees R4_final draw masks on test images on screen,
and every number shown comes from our `results/` files, not invented.

## Goals

- One app, sidebar navigation, 5 pages: **Mission map · Live inference · Telemetry · Models · Mission report**.
- Runs **offline** from one command (`python dashboard/server.py`), on the laptop and on a projector at 1366px and wider.
- Live inference with our actual weights (`deploy/models/R4_final/best.pt`, switchable to `rayen_f1`).
- The mission replay shows litter detections appearing on the map as the drone flies.

## Non-goals

- No light theme, no FR/EN toggle (see "my calls").
- No running tflite/int8 on the laptop: int8/fp16 are shown through the phone benchmark numbers we measured.
- No live WebSocket to a real drone; the data layer stays swappable, but only replay is built.
- No PDF export.

## Anti-goals (would be a failure even if it "works")

- Needs internet or a Google API key during the demo.
- Shows a number that is not in `results/` or produced by the model on screen.
- Inference that hangs the page or takes more than a few seconds per image.

## Constraints

- Plain HTML/CSS/JS, no npm, no build step (chosen: approach A). Python stdlib `http.server` plus the
  `ultralytics` 8.4.227 already installed.
- Leaflet + leaflet-heat copied from `Dronathon 3.0/ground/web/vendor/`; maps use `L.CRS.Simple` in local
  metres, so no tiles are needed. Charts are hand-drawn SVG (no chart library to download).
- Keep the SKYFORGE palette: bg `#0b1016`, panel `#121a23`, line `#223042`, drone `#22d3ee`,
  base `#22c55e`; one fixed color per litter class, used on every page.

## Approaches (decided)

- **A. Plain HTML/JS + small Python server (picked).** Matches `sim/boards_4up` and `sim/webapp_3d`;
  offline, one command, Python runs the model.
- C. React + Vite rebuild: nicer components but adds npm and a build step to a Python repo; more to break on demo day.
- Dropped: model in the browser (onnxruntime-web): the YOLO-seg mask decoding would have to be rewritten in JS.

## Pages

1. **Mission map (hero).** Replay of one simulated survey at 5 m altitude (`alt5m_x1`): beach outline, lawnmower
   path, drone icon + fading trail, coverage cells filling in, detections appearing by class as the frame that saw
   them is reached, ground-truth items toggleable. Bottom timeline: play/pause, 1×/2×/5×/10×, scrubber.
   Top bar: phase, mission clock, frames processed, detections so far, coverage %.
2. **Live inference.** Gallery of test images (`data/balanced_dataset/dataset_balanced_5D/test`) plus drag-and-drop.
   Pick one → server runs the model → masks drawn as colored polygons with class + confidence, inference ms, and the
   ground-truth masks side by side when the image is from the test set. Model selector: R4_final / rayen_f1.
   Confidence slider (re-filters client-side).
3. **Telemetry.** Cards for the replayed mission: altitude, speed, energy (J/image, J/m²), required vs achieved FPS
   with real-time margin (`sim_mission.csv`); Gazebo flight-control check (tracking error, altitude band, wind
   4 m/s vs none, battery %, endurance from `gazebo_metrics.csv`); the phone board card (`bench_phone.csv`:
   fp16/int8 × GPU/CPU, mean/p95 ms, FPS, memory).
4. **Models.** How it was built: foundation-model teachers (SAM 2, DINOv2, OWLv2) → YOLO11n-seg student; runs R0–R4
   (`results/R*_s0.json`), seed spread (`seeds_test.csv`), YOLO11n vs YOLO26n (`multiarch.csv`), quantization loss
   (`quant_loss.csv`), accuracy–latency chart, complexity (`model_complexity*.csv`).
5. **Mission report.** Unlocks at the end of the replay (also openable any time). Litter map with view selector
   (labelled / heatmap / zone density), class filter chips, per-class GT vs predicted counts, precision/recall,
   altitude comparison 3/5/7/10 m (`sim_mission.csv`), zone densities (`sim_zone_density.csv`), cleanup priority
   ranking (`llm_priority.csv`).

## Architecture

```
dashboard/
  build_data.py     # one-off: runs the sim (sim/run_demo.py functions) for alt5m_x1 with a fixed seed and dumps
                    # web/data/mission.json (world rect, poses with t, per-frame detections, deduped map, GT);
                    # converts the results CSV/JSON files into web/data/results.json
  server.py         # stdlib http.server: serves web/, GET /api/images, POST /api/infer {image|upload, model}
                    # → {ms, w, h, dets:[{cls, conf, poly}], gt:[...]}; models loaded once and kept warm
  web/
    index.html, style.css
    js/store.js     # replay clock + mission state (the swappable data layer)
    js/map.js, infer.js, telemetry.js, models.js, report.js, charts.js (tiny SVG helpers)
    vendor/leaflet*.{js,css}
    data/mission.json, results.json   # committed, so the demo needs no rebuild
  tests/            # pytest: build_data output shape, /api/infer on one test image
```

Inference uses `ultralytics.YOLO(weights).predict(img, imgsz=640, device='cpu')` and returns `masks.xy` polygons.
The first call warms the model at server start, so the jury never waits for loading.

## Calls I made (correct any of these)

- **English UI** (matches the report and the repo), no language toggle.
- The replay uses the **Python sim mission** (it has detections tied to frames); the Gazebo run shows up as the flight
  control validation on the Telemetry page, not as a second map, so the two simulators aren't mixed on one map.
- `mission.json` uses the **ground-truth/mock detector** at its existing seed unless running the real model over
  the sim frames is quick. The page labels which one was used (same MEASURED vs ESTIMATED honesty as the boards page).
- Port **8090** (8080 is taken by `sim/webapp_3d`).

## Left to the builder

The exact card layout, icons, the class color picks, and the SVG chart details.

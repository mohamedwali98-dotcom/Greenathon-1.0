# Sim Tier 1 (M3.8) Implementation Plan

> Executed natively (TDD) in this session. Spec: `WINNING_PLAN.md` §2.8 Tier 1.

**Goal:** a georeferenced, protocol-faithful simulated survey flight over a mosaic of test images, with a pluggable detector, that outputs a litter map and survey metrics.

**Architecture:** pure numpy/OpenCV. `geo.py` holds all geometry. `make_world.py` builds the virtual beach. `fly_mission.py` plans and flies (renders frames from the *true* pose, logs a *noisy* telemetry pose). `detectors.py` holds the detector interface. `litter_map.py` georeferences, de-duplicates and scores against ground truth. `run_demo.py` runs everything.

**Tech stack:** Python 3.12, numpy, opencv-python-headless, matplotlib, pytest (pinned in `requirements.txt`).

## Global constraints (from the spec and the brief)
- Nadir camera, speed ≤ 2 m/s, side overlap ≥ 60 %, front overlap ≥ 75 %.
- GSD = H · sensor_width / (image_width · f). Frames 640×640. Min detectable size ≈ 4–5 px × GSD.
- Altitudes 3, 5, 7 m (training band) + one 10 m run.
- Noise: GPS ±1.5 m horizontal, ±0.5 m vertical; altitude and yaw jitter; motion blur = speed × exposure / GSD.
- Swarm: N drones, one strip each, one shared map.
- Anchor: Chebba CHE-GCP01, 35.24100 N, 11.14150 E.
- Only `sim/`, `figures/sim_*.png`, `results/sim_*.csv`. No imports from `deploy/`.

## Conventions (decided here)
- Local frame: East/North metres from the anchor; the anchor is the world raster's top-left (north-west) corner. Row 0 = north.
- Yaw: degrees clockwise from north; the top of the image points along the heading.
- Pixel → body: right = (u − W/2)·gsd, forward = −(v − H/2)·gsd.
  Body → ENU: E = right·cos ψ + forward·sin ψ, N = −right·sin ψ + forward·cos ψ.
- Local → WGS84: equirectangular, R = 6,378,137 m (error < 1 mm over 100 m).
- Default camera: sensor width 6.4 mm, focal 5.0 mm → GSD = 0.2 cm/px per metre of height (5 m → 1.0 cm/px, the assumed native GSD of the test tiles).
- GPS error is a Gauss–Markov process (σ = 0.75 m, so ≈ 95 % within ±1.5 m; τ = 60 s), not white noise, as for real GNSS.

## Tasks
1. **geo.py**: `gsd_m`, `footprint_m`, `spacing_m`, `pixel_to_local`, `local_to_pixel`, `local_to_wgs84`, `wgs84_to_local`. Tests: GSD formula, footprint, overlap spacing, yaw 0/90/180 round trips, WGS84 round trip, 1 m north = 1/111,319.5 deg.
2. **make_world.py**: `build_world(image_dir, coco_json, cols, world_gsd, max_images)` → `World` (raster, objects with E/N/class/size, class names, anchor); `save`/`load`; CLI. Test on synthetic COCO + images: object positions match the pixels drawn.
3. **detectors.py**: `Detection(cls, score, u, v, w_px, h_px)`, `Detector.detect(frame, truth)`; `GroundTruthDetector` (recall, pixel noise, min size in px); `UltralyticsDetector` (lazy import, not tested). The phone contract is documented in the README.
4. **fly_mission.py**: `plan_lawnmower(rect, alt, cam, side, front, speed)`, `split_strips(rect, n)`, `render_frame(world, pose, cam)`, `fly(world, cfg, detector)` → frame records. Tests: line spacing honours overlap, speed cap, strips cover the area with no gaps, a rendered GT dot lands at `local_to_pixel`.
5. **litter_map.py**: `georeference`, `dedupe(radius)`, `match_to_truth`, `zone_density`, `survey_metrics` (count error, localisation error, FPS needed vs achieved, J/m²), `plot_map`. Tests: two views of one object → one; two objects 3 m apart → two; known pose → known lat/lon.
6. **run_demo.py**: synthetic world (or real `--images/--coco`), runs 3/5/7/10 m single-drone + a 3-drone swarm at 5 m with the mock detector → `results/sim_mission.csv`, `figures/sim_litter_map.png`.

## Review focus
- Yaw sign error (map mirrored): pinned by the yaw-90 test and by the render→detect→georeference round-trip test.
- GPS noise larger than the de-dup radius splits one object into two: the demo reports duplicates through the count error; the radius is a CLI flag.
- Footprint wider than the area (10 m run over a small world): the planner must still produce at least one line.
- Frames partly outside the world: rendered black, and GT objects outside the frame are not "detected".
- COCO category id 0 = super-category (Roboflow): class names come from the JSON, id 0 is skipped if no annotation uses it.

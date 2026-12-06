# sim/

**Owner:** Wali (M3)

Simulated drone mission (bonus +10), Tier 1 of `WINNING_PLAN.md` §2.8 (task M3.8). Blender map (Tier 2) lives in `Cad/3D modeling/`.

## Run

```powershell
py -3.12 -m venv sim/.venv
sim/.venv/Scripts/python -m pip install -r sim/requirements.txt
sim/.venv/Scripts/python -m pytest -q sim/tests          # geometry + pipeline tests
sim/.venv/Scripts/python sim/run_demo.py                 # mock mission on synthetic tiles
```

Report figures: `sim/.venv/Scripts/python sim/make_figures.py` → `figures/sim_*.png` (captions and commands in `figures/sim_CAPTIONS.md`). Same `--images/--coco/--detector` options as `run_demo.py`.

Outputs: `results/sim_mission.csv` (one row per run), `results/sim_zone_density.csv` (items / 100 m² per class per zone, GT vs map), `figures/sim_litter_map.png`.

Default runs: 3, 5, 7 m (training band) + 10 m (altitude effect), 1 drone each, then a 3-drone swarm at 5 m.

## What it simulates

| Step | File | Model |
|---|---|---|
| Virtual beach | `make_world.py` | Mosaic of test tiles anchored at Chebba CHE-GCP01 (35.24100 N, 11.14150 E) = top-left corner. GT = COCO annotation centroids, in metres. |
| Flight plan | `fly_mission.py` | Boustrophedon E–W lines from the camera footprint: nadir, 2 m/s (max), 60 % side / 75 % front overlap. GSD = H·sensor_w/(img_w·f). Camera 6.4 mm / 5 mm → 1 cm/px at 5 m. Swarm = N strips, one per drone. |
| Noise | `fly_mission.py` | Frames rendered from the TRUE pose (alt jitter σ 0.15 m, yaw jitter σ 2°, motion blur = speed·exposure/GSD). Telemetry = GNSS Gauss–Markov error σ 0.75 m/axis (≈95 % in ±1.5 m), baro σ 0.25 m (≈ ±0.5 m), compass σ 1°. |
| Detection | `detectors.py` | Pluggable; mock = ground truth projected into the frame (recall, pixel noise, min size 4 px). |
| Map | `litter_map.py` | Pixel → metres (telemetry altitude) → rotate by yaw → WGS84; de-dup same class within 1.5 m; match to GT; density per class per zone; real-time margin; J/img and J/m². |

## Detector contract (for the real model)

```python
class MyDetector:
    last_latency_s = None          # optional: set after each call to report on-device time
    def detect(self, frame, truth=None) -> list[Detection]:
        # frame: 640x640x3 uint8 BGR, nadir. truth: ignore it (mock only).
        # return Detection(label="Plastic", score=0.83, u=cx_px, v=cy_px, w_px=bw, h_px=bh)
```

Labels are matched to the world's class names by case-insensitive prefix (`Cardboar` → `Cardboard`).

- **Laptop, Ultralytics model:** already wired: `--detector ultralytics --weights <best.pt | onnx | ncnn dir>` (needs `pip install ultralytics`, same version as `train/`).
- **Phone (deploy/ TFLite app):** not wired, since sim/ must not import deploy/. Write a ~20-line class like above that JPEG-encodes `frame` (`cv2.imencode`), sends it to the phone (HTTP POST or adb), and parses the boxes it returns. Set `last_latency_s` from the phone's own timing. Then pass it in `run_demo.py` where the `UltralyticsDetector` branch is.

## Placeholders to replace before the pitch

- `--mock-latency-ms 125` (≈ 8 FPS) and `--board-watts 4.0` are placeholders. Replace them with the phone's measured numbers: `--board-fps <FPS> --board-watts <W>`. The CSV columns `fps_source` / `watts_source` show which values were used.
- Synthetic tiles: pass `--images <test dir> --coco <test dir>/_annotations.coco.json` (never-seen test split, from `data/`). `--world-gsd` = assumed native GSD of the tiles (default 0.01 m/px ≈ 5 m flight).
- Video for the pitch: `--frames-dir sim/out/frames` saves annotated frames per run, then e.g. `ffmpeg -framerate 8 -pattern_type glob -i "sim/out/frames/alt5m_x1/*.jpg" mission.mp4`.

## Known limits (state them in the report)

- GNSS error (±1.5 m) dominates localisation error (~0.6–1.1 m mean) and splits some objects into two map points across lines (count error +5–20 %). RTK GNSS would remove most of it.
- Tiles are pasted without blending, and the mock detector does not look at pixels: the counts measure the *survey geometry*, not the model. With the real model, recall/precision come from the model.
- Turns are not modelled (constant speed), and the flat ground is at sea level.

## Board simulator (4-corner demo)

`python sim/board_sim.py --weights <best.pt> [--seconds 30] [--live]` runs the model on test images and replays it at four boards' speeds in a 2x2 split screen (Jetson Orin Nano, Redmi phone, Pi 5, ESP32-S3) with each board's card; writes `sim/out/board_demo.mp4`, `figures/boards_demo_frame.png`, `figures/boards_comparison.png`. Board numbers live in `sim/boards.yaml` (`status: estimated | measured`).

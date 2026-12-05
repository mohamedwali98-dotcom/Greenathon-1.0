# Wali — M3 · Embedded (phone), Simulation, AI Agent & Demo

Extracted from `WINNING_PLAN.md` (the full plan wins if the two differ).

> **Board = Wali's phone (Redmi Note 14 Pro+).** Follow `docs/superpowers/plans/2026-12-05-phone-embedded.md` instead of the Raspberry Pi steps M3.1–M3.7 and M3.9 below (kept for reference if a Pi turns up). Why: `docs/HARDWARE_SELECTION.md`.

## Points you own

| Part | Criterion | Pts | What we hand the jury | Ready by |
|---|---|---|---|---|
| **P3** | Ablation table, gain of each contribution | 5 | `tables/p3_ablation.csv` built automatically by the agent | Sun 07:00 |
| **P5** | Export to a board format | 3 | `.onnx` + NCNN (FP16) folder | Sat 22:00 (pipeline) / Sun 06:45 (final) |
| **P5** | Runs on the board | 3 | Live run in the slot + video backup | Sun 08:30 |
| **P5** | FPS level (6 · 4 · 2 · 1) | 6 | `bench_pi.py` output at 640×640 | Sun 08:30 |
| **P5** | Latency p50 / p95 (4 · 2 · 1) | 4 | Same script (per-image timings, warm-up excluded) | Sun 08:30 |
| **P5** | RAM + model size (MB) | 3 | Peak RSS + size on disk | Sun 08:30 |
| **P5** | Power W, J/image, FPS/W with USB wattmeter | 5 | Meter photo/video + `energy.csv` (idle and load) | Sun 08:30 |
| **P5** | Temperature + throttling | 2 | 5-min soak: temp/clock/throttle log + plot | Sun 08:00 |
| **P5** | Accuracy kept after FP16/INT8 (mAP loss) | 2 | FP32 vs FP16 (vs INT8) mask mAP on val/test | Sun 07:30 |
| **P5** | MACs/FLOPs + params | 2 | `model.info()` + convention stated (MACs = FLOPs/2) | Sat 22:00 |
| **P6** | Agent launches experiments + logs params | 4 | n8n workflow driving `run_exp.py` | Sun 01:00 |
| **P6** | Automatic metrics + ablation building | 3 | `make_ablation.py` node | Sun 04:00 |
| **P6** | Automatic accuracy–latency–energy Pareto + workflow diagram | 3 | `pareto.py` node + n8n canvas export | Sun 07:30 |
| **P7** | 5-min pitch with demo | 3 | Deck + Pi live demo + mission video | Sun 12:45 |
| **P7 / impact** | Local LLM litter report (statistics + cleaning priority, RAG) | — | `results/llm_report.md` from `llm/` | Sun 08:00 |
| **Demo** | Gazebo PID flight of our drone on the survey path | — | `sim_gazebo/` plots + recording | Sun 08:00 |
| **Bonus** | Simulated UAV mission close to reality | +10 | Lawnmower mission at survey altitude, Pi in the loop, litter map + video | Sun 07:00 |

## Your timeline

| Time | Wali |
|---|---|
| **Sat 19:00–20:15** | Pi 5 OS + Python + NCNN; benchmark **pretrained** yolo11n-seg & yolo26n-seg at 640 |
| **20:15 — Gate 1** | Report Pi latency → pick the student family |
| **20:15–23:00** | Export pipeline (ONNX, NCNN FP16, INT8 try), `bench_pi.py`, power-meter protocol, thermal soak |
| **23:00 — Gate 2** | Bench works end-to-end on a real checkpoint |
| **23:00–01:00** | **n8n agent online** (drives M2's run queue) + ablation builder |
| **01:00 — Gate 3** | — |
| **01:00–04:00** | Sim Tier 1 (mission generator + flyover → Pi-in-the-loop run); agent keeps runs going |
| **04:00–06:30** | **Sleep 04:00–07:00** |
| **06:30 — Freeze 1** | — |
| **06:30–08:30** | (07:00) final export + full bench + energy + thermal → **Pareto with board numbers** |
| **08:30 — Freeze 2** | Board frozen: model, script, meter, cooler, spare SD card |
| **09:00–12:00** | **Jury slot (15 min)** + pitch deck + demo video |
| **12:00–13:00** | Pitch rehearsal ×2 |
| **13:00–16:00** | **Pitch + live demo** |

## Conventions

Conventions: every command runs from the repo root. `E` = epoch budget fixed at Gate 1. `SPLITS` = `train/valid/test` of **Roboflow v1** (§2.1) unless stated. Every run writes `results/<exp>_s<seed>.json`; nothing else counts as a result.

## Your tasks

**M3.1 Raspberry Pi 5 setup (Sat 19:00–20:00)**
- [ ] Raspberry Pi OS 64-bit (Bookworm), Active Cooler fitted, official 27 W USB-C PSU through the inline USB-C meter.
- [ ] `python3 -m venv ~/gs && source ~/gs/bin/activate && pip install ultralytics==8.4.227 ncnn psutil` (same Ultralytics version as training; 8.4.227 = latest on 4 Dec 2026).
- [ ] Check `vcgencmd measure_temp`, `vcgencmd get_throttled`, `vcgencmd measure_clock arm`, `vcgencmd pmic_read_adc` respond.

**M3.2 Gate 1 latency (20:00–20:15)**
- [ ] On the laptop: `yolo export model=yolo11n-seg.pt format=ncnn imgsz=640 quantize=16` and the same for `yolo26n-seg.pt`; copy to the Pi.
- [ ] On the Pi: `python deploy/bench_pi.py --model yolo11n-seg_ncnn_model --n 100` and the same for YOLO26 → post p50/p95/FPS in the team chat. The fastest model that keeps the best FPS level becomes the student family.

**M3.3 Export pipeline (20:15–21:30)** → P5 export (3)
- [ ] `deploy/export.py --weights W`: `format=onnx` (deliverable), `format=ncnn quantize=16` (board; NCNN export is FP16-only), INT8 data point via `format=onnx quantize=8 data=<yaml>` run with ONNX Runtime on the Pi (§2.2). Calibrate INT8 on **train** images only. (`half` / `int8` are deprecated since Ultralytics 8.4.80.)

**M3.4 `bench_pi.py` (21:30–22:30)** → P5 FPS (6), latency (4), resources (3)
- [ ] Input: real test images letterboxed to exactly 640×640; 30 warm-up runs; then N = 300 timed runs, batch 1, `time.perf_counter()` around the full call (pre-process + inference + post-process) and Ultralytics' own `speed` split (inference only).
- [ ] Output: FPS = N / wall time, p50, p95, mean, peak RSS (`resource.getrusage(...).ru_maxrss`), model size on disk, both definitions of latency (ask the jury which one they score).
- [ ] Background thread logs temperature, ARM clock and `get_throttled` every 1 s to `thermal.csv`.
- [ ] `--meter-watts` prompt: type the meter's average → prints J/image = W / FPS and FPS/W (Appendix A).

**M3.5 Energy protocol (22:30–23:00)** → P5 energy (5)
- [ ] Idle 60 s → `P_idle`; load run ≥ 120 s → `P_load` (meter average, or 10 photos at 10 s intervals). Report gross and net (`P_load − P_idle`) J/image, FPS/W. Film the meter next to the terminal. Optional cross-check: Pi 5 PMIC rails (`vcgencmd pmic_read_adc`), logged automatically for the agent's Pareto sweep.

**M3.6 Thermal soak (23:00–23:20)** → P5 temperature (2)
- [ ] 10 min continuous inference with the cooler → plot temperature, clock, FPS vs time; report max temperature and the `get_throttled` value (`0x0` = never throttled).

**M3.7 Quantization loss and complexity (any time after 23:00, on the laptop)** → P5 (2 + 2)
- [ ] `yolo val model=<exported model> data=data/balanced_v1.yaml split=val imgsz=640` for FP32 `.pt`, NCNN FP16 and ONNX INT8 → Δ mask mAP50-95 table (repeat on test for the final model).
- [ ] `YOLO(W).info()` → parameters and GFLOPs at 640; state MACs ≈ GFLOPs / 2.

**M3.8 Simulated mission, Tier 1 (23:00–03:00) → +10 bonus** — see §2.8.

**M3.9 Final board run (07:00–08:30)** — final NCNN model, full bench, energy, soak, demo script; freeze at 08:30.

**M3.11 n8n agent (23:00–01:00, then runs all night)** → P6 (10 pts) — see §2.7. Build the n8n workflow that drives M2's `run_exp.py` queue, `make_ablation.py` and `pareto.py` (Appendix A `pareto_mask`), feed it the Pi numbers in the morning, export `agent/n8n_workflow.json` + `agent/workflow_diagram.png`. Cut line 00:30 → Python `agent/agent.py`.

**M3.12 Local LLM litter report — RAG + vector DB (background session, any time; uses `sim/` output)** → P7 demo/impact (SDG 14/15)
- [ ] `ollama pull qwen3:4b`; everything runs locally (no cloud API).
- [ ] Ingest the drone's detections (one record per object: class, confidence, mask area, lat/lon, zone, frame, timestamp — the `sim/` litter-map output now, real flights later), compute the statistics in Python (count and density per class per zone, total area, trend between flights) and a **cleaning-priority score** per zone (deterministic formula: hazard weight of the class × density × area × proximity to the water line).
- [ ] Embed the detections and a small knowledge base (class hazard notes, cleanup guidelines, SDG 14/15 context) into a local vector DB; RAG retrieves context for the zone being reported.
- [ ] `qwen3:4b` writes the report (summary, per-zone statistics table, ranked cleaning priorities with reasons). Every number in the report comes from the computed statistics, never from the LLM; a check fails the report if it quotes a number that isn't in the stats.
- Output: `llm/` code + `results/llm_report.md`. Cut line: if the LLM step fails, ship the statistics + priority table alone.

**M3.13 Gazebo PID flight simulation of our drone (background session; off the critical path)** → pitch demo + bonus realism
- [ ] Start from the CAO 14.0 stack (`D:/Projects 2026/CAO 14.0/DJI Matrice 400/gazebo_sim`: Gazebo Harmonic in WSL Ubuntu-24.04, cascaded PID, wind and gusts, tuner window, auto-tune) and port it to **our** airframe (`Cad/3D modeling/Assem2` part STLs, CFRP mass, drag from `Cad/Aero dynamic resictance/`).
- [ ] Improvements over CAO 14.0: fly the `sim/` lawnmower survey plan as waypoints (not only step tests), a nadir camera that records frames along the path, PID anti-windup + feed-forward, wind from our CFD drag, a metrics script (path-tracking error, altitude hold inside the 3–7 m band, ground speed ≤ 2 m/s, energy estimate per m²).
- Output: `sim_gazebo/` + `results/gazebo_*.csv` + `figures/gazebo_*.png` + a short screen recording for the pitch. Cut line: if Gazebo does not fly by Sun 03:30, keep the plots from whatever runs and drop the live demo.

**M3.10 Pitch and demo (09:00–12:45)** — deck (§6.4), demo video backup, A4 results card, jury slot (§6.5).

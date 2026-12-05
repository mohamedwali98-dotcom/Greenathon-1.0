# Phone as the Jury Board (P5) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the final student model on Wali's Redmi Note 14 Pro+ (Snapdragon 7s Gen 3) at 640×640 and produce every P5 number (FPS, p50/p95, RAM, size, W, J/image, FPS/W, temperature/throttling, quantization loss, FLOPs/params) plus the live demo.

**Architecture:** The laptop exports the model to TFLite (FP16 and INT8) and drives the phone over `adb`. The phone runs TensorFlow Lite's official `benchmark_model` binary (GPU delegate) for timings and memory. A laptop script logs battery current/voltage/temperature over `adb` at 1 Hz and computes energy. All numbers land in `results/` as CSV.

**Tech Stack:** Python 3.11+, `ultralytics==8.4.227`, `numpy`, `pytest`, Android platform-tools (`adb`), TFLite `benchmark_model` (Android arm64 build), USB-C inline power meter.

**Spec:** Challenge spec PDF §7 (board scale, measurement at 640×640 with the jury) + `WINNING_PLAN.md` §2.2 (board decision now = smartphone, decided 5 Dec 2026 in conversation: no Pi/Jetson/Hailo available).

## Global Constraints

- Input exactly **640×640**; same model file for the jury, the report and the demo.
- Category = **single-board computer / smartphone (local execution)**: level 1 = **≥ 10 FPS**, p95 **< 150 ms**.
- Inference must run **on the phone** (no cloud, no laptop).
- Export precision via `quantize=16` / `quantize=8` (not `half` / `int8`, deprecated since Ultralytics 8.4.80).
- INT8 calibration on **train** images only.
- Every reported number comes from a CSV in `results/`.
- Phone energy caveat is stated in the report: meter on the charger line with battery at 100 %, cross-checked with the phone's own battery current.

## Review Focus

1. **Battery current sign / units differ between phones** (µA vs mA, negative when discharging) → `power_from_raw` must normalise to positive watts; test with both signs and both scales.
2. **Phone throttles after a few minutes** → the soak run must log temperature and FPS over ≥ 10 min, and the report quotes the sustained FPS, not the first-minute FPS.
3. **`benchmark_model` output format** may not include percentiles → Task 2 decides the timing path before anything depends on it.
4. **Meter reading while charging** → measure at 100 % charge and report idle vs load difference; never a single loaded value.
5. **GPU delegate silently falling back to CPU** for unsupported ops → check the delegate log line in Task 2 and record which delegate actually ran.

---

### Task 1: Export the models and their complexity numbers

**Files:**
- Create: `deploy/export_phone.py`
- Test: `deploy/tests/test_export_phone.py`

**Interfaces:**
- Produces: `export_all(weights: str, data_yaml: str, out_dir: str) -> dict[str, str]` mapping `"fp32_pt" | "tflite_fp16" | "tflite_int8"` → file path; `model_complexity(weights: str) -> dict` with keys `params`, `gflops`, `macs_g` (= gflops / 2), `size_mb`; writes `results/model_complexity.csv`.

- [ ] **Step 1:** Write `test_model_complexity_keys` (calls `model_complexity("yolo11n-seg.pt")`, asserts keys present, `macs_g == gflops / 2`, `2.5e6 < params < 3.5e6`) and `test_export_all_creates_files` (exports `yolo11n-seg.pt` with `coco8-seg.yaml` into a tmp dir, asserts the three paths exist and sizes > 1 MB).
- [ ] **Step 2:** Run `pytest deploy/tests/test_export_phone.py -v` → Expected: FAIL (module missing).
- [ ] **Step 3:** Implement both functions with `YOLO(w).export(format="tflite", imgsz=640, quantize=16)` and `quantize=8, data=data_yaml`; complexity from `YOLO(w).info()`.
- [ ] **Step 4:** Run the tests → Expected: PASS.
- [ ] **Step 5:** Commit `feat(embedded): tflite export + complexity table`.

### Task 2: Phone setup and timing-path decision (gate 20:30)

**Files:**
- Create: `deploy/PHONE_SETUP.md` (what was done, what printed)

- [ ] **Step 1:** Phone: Developer options → USB debugging on; `adb devices` lists it.
- [ ] **Step 2:** Download the Android arm64 `benchmark_model` binary (TensorFlow Lite performance tools page), `adb push` it and the FP16 model to `/data/local/tmp/`, `chmod +x`.
- [ ] **Step 3:** Run `adb shell /data/local/tmp/benchmark_model --graph=/data/local/tmp/m_fp16.tflite --use_gpu=true --num_runs=300 --warmup_runs=30 --report_peak_memory_footprint=true`, then the same with `--use_gpu=false --num_threads=4`. Save both outputs to `results/raw/bench_gpu.txt`, `results/raw/bench_cpu.txt`.
- [ ] **Step 4: Decide and write down in `PHONE_SETUP.md`:** (a) faster delegate (check the log says the GPU delegate was applied to the graph); (b) whether the output contains per-run percentiles. **If yes** → Task 3 parses them. **If no** → Task 3 times runs with `--num_runs=1` inside a single `adb shell` loop **is not allowed** (reloads the model); instead use the **TFLite benchmark Android app (APK)** or a minimal app that logs per-frame ms — pick whichever prints per-run times, and note it.
- [ ] **Step 5:** Post FPS (1000 / avg ms) for YOLO11n-seg and YOLO26n-seg FP16 in the team chat → Gate 1 picks the student family. If both are ≥ 25 FPS, M2 may train **YOLO11s-seg** as the student (more mAP, still level 1).
- [ ] **Step 6:** Commit `docs(embedded): phone setup + timing path`.

### Task 3: Benchmark runner and latency statistics

**Files:**
- Create: `deploy/phone_bench.py`
- Test: `deploy/tests/test_phone_bench.py`

**Interfaces:**
- Consumes: model paths from Task 1; timing path from Task 2.
- Produces: `parse_times(text: str) -> list[float]` (per-run ms), `latency_stats(ms: list[float]) -> dict` with `p50_ms`, `p95_ms`, `mean_ms`, `fps` (= 1000 / mean_ms), plus CLI `python deploy/phone_bench.py --model PATH --runs 1024 --delegate gpu` writing `results/bench_phone.csv` (one row per run config, incl. `peak_mem_mb`, `model_mb`, `delegate`).

- [ ] **Step 1:** Write `test_latency_stats_percentiles` (95 × 100 ms + 5 × 200 ms → `p50_ms == 100`, `100 <= p95_ms <= 200`, `fps == 1000 / mean_ms`) and `test_parse_times_from_sample` using a saved sample of the real output from Task 2 (`deploy/tests/data/bench_sample.txt`).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement (reuse Appendix A `latency_stats` maths). **Step 4:** Run → PASS.
- [ ] **Step 5:** Real run: 1,024 timed images after 30 warm-ups, FP16 on the chosen delegate → `results/bench_phone.csv`. Expected: ≥ 10 FPS and p95 < 150 ms (level 1).
- [ ] **Step 6:** Commit `feat(embedded): phone benchmark + latency stats`.

### Task 4: Power, energy and thermal logger

**Files:**
- Create: `deploy/phone_power.py`
- Test: `deploy/tests/test_phone_power.py`

**Interfaces:**
- Produces: `power_from_raw(current_raw: int, voltage_raw: int) -> float` (watts, always ≥ 0; current in µA or mA, voltage in µV or mV, auto-detected by magnitude); `energy_metrics(p_load_w: float, p_idle_w: float, fps: float) -> dict` with `J_per_img`, `J_per_img_net`, `fps_per_W`; CLI `--seconds 600 --tag load` logging `current_now`, `voltage_now`, `temp` (÷10 → °C) from `/sys/class/power_supply/battery/` and the max of `/sys/class/thermal/thermal_zone*/temp` at 1 Hz to `results/power_<tag>.csv`.

- [ ] **Step 1:** Write `test_power_units_and_sign` (−500000 µA, 4,000,000 µV → 2.0 W; 500 mA, 4000 mV → 2.0 W) and `test_energy_metrics` (8 W load, 3 W idle, 10 FPS → 0.8 J, 0.5 J net, 1.25 FPS/W).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Protocol (battery at 100 %, charger → USB-C meter → phone, screen at fixed brightness, Wi-Fi/Bluetooth off): idle 60 s (`--tag idle`), then load during a 600 s benchmark (`--tag load`), photographing the meter every 30 s. Write `results/energy_phone.csv` with meter W and phone-reported W side by side.
- [ ] **Step 6:** Soak plot `figures/phone_thermal.png`: temperature and FPS vs time over the 600 s; report sustained FPS and max °C.
- [ ] **Step 7:** Commit `feat(embedded): phone power/thermal logger`.

### Task 5: Quantization loss (2 pts)

**Files:**
- Create: `deploy/quant_loss.py` → `results/quant_loss.csv`

- [ ] **Step 1:** `yolo val` the FP32 `.pt`, TFLite FP16 and TFLite INT8 on the **val** split at 640 (and on test for the final model), using our pycocotools evaluator from `eval/` for mask mAP50-95.
- [ ] **Step 2:** Expected: FP16 loss < 0.5 pt; INT8 loss reported whatever it is. If INT8 is faster on the phone and loses < 1.5 pt, consider it for deployment; otherwise deploy FP16.
- [ ] **Step 3:** Commit `feat(embedded): quantization loss table`.

### Task 6: Demo and jury runbook

**Files:**
- Modify: `WINNING_PLAN.md` §0 line 1, §2.2, §6.5, M3 tasks (board = phone; link this plan)

- [ ] **Step 1:** Demo: Ultralytics Android app or the TFLite example app with our model, showing masks on test images and on the live camera pointed at printed test images; record a backup video.
- [ ] **Step 2:** Rewrite §6.5 runbook for the phone: show model/RAM (`adb shell getprop ro.product.model`, `cat /proc/meminfo`), idle power 60 s, `phone_bench.py` run, energy, soak plot, quant table, live demo. Bring: phone, cable, charger, USB-C meter, laptop with adb, printed results card.
- [ ] **Step 3:** Dry run at 08:00, freeze at 08:30.
- [ ] **Step 4:** Commit `docs: phone as jury board`.

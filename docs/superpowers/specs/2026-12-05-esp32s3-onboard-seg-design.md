# On-board litter segmentation on ESP32-S3 (with Raspberry Pi checker) — Design

Date: 2026-12-05 · Status: draft, waiting for team approval

## Intent and why
Run the litter segmentation model **on the drone, on an ESP32-S3**, because it draws far less power than a
single-board computer. The ESP32-S3 is the board the jury measures (microcontroller category).
A Raspberry Pi receives what the ESP sees and **checks the ESP's results**.

## Goals
- Model runs on the ESP32-S3 at the jury's **640×640** input, producing instance masks.
- Highest FPS / lowest latency reachable on the S3. Target: **p95 < 1000 ms** (2 pts) and **≥ 0.5 FPS** (level 3, 2 pts).
- Lowest energy per image (J/image) and good FPS/W, measured with the USB wattmeter.
- Pi gives an independent check: how close the ESP masks are to a stronger reference.
- Every speed-up is justified by a paper or vendor benchmark (report / originality).

## Non-goals
- Level 1 FPS (≥ 5 FPS at 640×640 needs ≤ ~0.3 GFLOPs — too small to see litter). Not chased.
- Patch-based inference (MCUNetV2) implementation — cited only.
- Autofocus.

## Anti-goals (failure even if it "works")
- Model so small that mask mAP collapses — P3/P4 are worth 40 pts vs ~10 for speed.
- Sending every full image over Wi-Fi in flight — kills the low-power argument.
- ESP pipeline not working by 08:30 on 6 Dec.

## Constraints (from the spec and research)
- Measured at 640×640 input; FPS, p50/p95, RAM, model size, W, J/image, FPS/W, temperature.
- ESP32-S3 effective speed ≈ **1.3–1.7 GFLOPs/s** INT8 (espdet_pico: 0.60 GFLOPs → 450 ms @416; YOLO11n: 6.5 GFLOPs → 3.9 s @640).
  → model budget **≤ ~1.3 GFLOPs** at 640×640 for p95 < 1 s.
- Board needs **8 MB PSRAM** (e.g. N16R8 module). ESP-IDF ≥ v5.3, latest ESP-DL + esp-ppq.
- Masks must come from the final model; quantization accuracy loss must be measured (2 pts).

## Approaches considered
| | Approach | Trade-off |
|---|---|---|
| A | Pi 5 does everything, scored on Pi | Most speed points (~6–10), but ~6–8 W on board |
| **B (picked)** | **ESP32-S3 captures + segments; Pi checks** | Lowest watts on the drone; ~3/10 speed points |
| C | ESP32-S3 alone, no checker | Same speed, no way to show the tiny model is right |

Team picked B, and picked the **ESP32-S3 as the jury board**. Considered and not available tonight: ESP32-P4 (2.2–2.5× faster, same category).

## Design

### Hardware (drone side)
- ESP32-S3 with 8 MB octal PSRAM + **OV5640 fixed-focus** (if only AF: lock focus at infinity).
  Fallback camera: OV2640 (faster, lower power, noisier).
- Camera outputs **RGB565 at 640×640 directly** (sensor crop/scale) → no JPEG decode, no resize on the ESP.
  *To check:* esp32-camera `set_res_raw` support on OV5640; else capture 640×480 and letterbox.
- Power through the USB wattmeter for the jury.

### Models — two-step teacher chain
1. **Teacher (big):** SAM 2 pseudo-masks → **YOLO26n-seg** (Rayen's P3 model). Runs on the Pi.
2. **Student (ESP):** **pico-size YOLO11-based seg model** (espdet_pico backbone, 0.36 M params, + light proto mask head,
   fewer proto channels), **≤ 1.3 GFLOPs at 640×640**, distilled from YOLO26n-seg (Hinton-style logits + mask KD).
3. **INT8 quantization** with esp-ppq: calibration on our balanced drone images, percentile calibration + bias
   correction, box/score/mask outputs kept as separate branches, box decoding moved to post-processing.
   Report FP32 vs INT8 mask mAP (2 pts).

### ESP firmware pipeline
- Core 0: camera capture (DMA → PSRAM), Wi-Fi send. Core 1: ESP-DL inference + mask post-processing.
  Double-buffered frames so capture overlaps inference (FPS ≈ 1 / inference time).
- Power: 240 MHz during inference, light sleep between frames, camera standby between captures,
  Wi-Fi in modem-sleep except during a send burst.
- Mission mode: infer only when the drone has moved ~one image footprint (GPS speed × time), skip the rest.
  Optional: cheap "empty frame" skip (idea from CEASC / ROI-Gated SAHI) if time allows.
- Benchmark mode (jury): fixed set of 640×640 test images from flash/SD, logs per-image latency (esp_timer),
  FPS, p50/p95, free heap/PSRAM, model size, internal temperature sensor → CSV over serial.

### ESP → Pi link
- Wi-Fi, ESP as client to the Pi (ground station / laptop hotspot). UDP or HTTP POST.
- Every frame: results only (boxes, classes, scores, RLE masks, latency). Every Nth frame: the JPEG image.
  Jury demo: N = 1.

### Pi checker
- Runs the **teacher YOLO26n-seg** on the received images and compares with ESP results:
  per-image mask IoU / agreement, plus running mean. Also runs the student **FP32 ONNX** to isolate the
  quantization loss. Live dashboard for the pitch (Ayoub's A8).

## Expected results (to be measured)
- Latency ~0.7–1.3 s per image → FPS level 3, p95 band 2 pts (if < 1000 ms) else 1 pt.
- Energy: ESP ~0.5 W (unmeasured) × ~1 s ≈ 0.5 J/image.

## Left to the builder
- Exact student width/depth to hit ≤ 1.3 GFLOPs (measure with thop / ultralytics `info()`).
- Wire format of the result message, JPEG quality, value of N.
- Whether the mask head runs proto at 160×160 or 80×80 (pick the faster one that keeps mAP).

## Calls I made (check these)
- Pi role = teacher referee + FP32 reference (both).
- Link = Wi-Fi to a ground-station Pi.
- Final submitted model for P4 test-set ranking = **the ESP student model** (team decision). Predictions JSON
  comes from the student's FP32 weights (`.pt`, the deliverable); the INT8 ESP version is evaluated on the same
  test set to report the quantization loss. YOLO26n-seg stays the teacher and the Pi referee, and is reported
  in the ablation as the upper bound.
- **Risk:** P2 requires the baseline to be an *unmodified* family network (YOLO11n-seg). The pico student is
  smaller, so its mask mAP may be **below** the baseline → the P3 "gain vs baseline" points (up to 6) may be lost.
  Mitigation: the ablation also trains the pico student *without* teachers, so the gain of SAM 2 + distillation
  is shown at equal size; and the report states the accuracy-vs-energy trade-off openly.

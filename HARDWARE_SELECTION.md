# Hardware Selection — Jury Board (P5, 30 pts)

**Decision (5 Dec 2026): Wali's smartphone, Xiaomi Redmi Note 14 Pro+ (Snapdragon 7s Gen 3), TFLite FP16 on the GPU delegate, 640×640.**
Implementation steps: `docs/superpowers/plans/2026-12-05-phone-embedded.md`.

## 1. What the spec scores

Every board is scored **inside its own category** (spec §7). FPS, p50/p95 latency, RAM, model size, power (W), J/image, FPS/W and temperature are measured on the team's board, at **640×640**, with a jury member, using a **USB wattmeter**.

| Category | FPS level 1 · 2 · 3 · 4 | p95 latency (4 · 2 · 1 pts) |
|---|---|---|
| Embedded GPU (Jetson…) | ≥ 30 · 15–30 · 5–15 · < 5 | < 40 · 40–100 · > 100 ms |
| **Single-board computer or smartphone (local)** | **≥ 10 · 5–10 · 2–5 · < 2** | **< 150 · 150–500 · > 500 ms** |
| Microcontroller (STM32, ESP32…) | ≥ 5 · 2–5 · 0.5–2 · < 0.5 | < 300 · 300–1000 · > 1000 ms |

What decides the choice: (1) can it reach **level 1** with a segmentation model at 640; (2) can the **USB wattmeter** measure it cleanly; (3) can a bigger model run (better test mAP, P4 rank); (4) do we **own** it tonight.

## 2. Options compared

| Board | Owned? | Expected speed (YOLO-n-seg, 640) | Energy measurement | Setup effort | Expected P5 | Verdict |
|---|---|---|---|---|---|---|
| **Jetson Orin Nano (Super)**, TensorRT FP16 | No | ≫ 30 FPS; room for an **s-size** model | Clean with a 20 V USB-C PD trigger cable into the barrel jack, meter on the USB-C side (its own USB-C port is data only) | 2–4 h if JetPack is installed | 27–30 + better P4 rank | **Best if we had it** |
| **Raspberry Pi 5 + Hailo-8L AI HAT** | No | ≈ 40 FPS YOLO11n-seg, −1.6 pp mask mAP | Clean (USB-C PD meter, 5 A) | 3–5 h: Hailo compiler needs x86 Linux with ≥ 16 GB RAM; no YOLO26-seg; organizers must confirm it is still "single-board" | 28–30 | Second |
| **Raspberry Pi 5** (CPU), NCNN FP16 | No | Estimated 7–10 FPS (no published seg benchmark); level 1 needs cooler + overclock | Clean, but the meter must pass **5 V / 5 A** PD | 1–2 h | 22–27 | Third |
| **Smartphone — Redmi Note 14 Pro+** (Snapdragon 7s Gen 3), TFLite GPU | **Yes** | Expected well above 10 FPS on the GPU; possibly room for **YOLO11s-seg** (measure tonight) | **Weak spot:** a USB meter on a phone measures charging. Workaround: battery at 100 %, charger → meter → phone, report idle vs load difference, cross-check with the phone's own battery current over `adb` | 1–2 h | 25–29 | **Chosen** |
| **ESP32-S3** (ESP-DL) | Yes (earlier idea) | ESP-DL has **no segmentation**; YOLO11n *detection* ≈ 5.6 s per 640 frame → level 4 | Clean | Masks would have to be built by us | Low | **Rejected** |

Sources: Ultralytics Raspberry Pi / Jetson / Hailo / export docs and Espressif `coco_detect` component (checked 5 Dec 2026); details and references in `WINNING_PLAN.md` §2.2 and §7. Speeds for boards we do not own are estimates until measured.

## 3. Boards equivalent to the phone

For scoring, the phone is already in the Raspberry Pi category. In raw hardware (chip class, not measured):

| Board | Compared with the Redmi Note 14 Pro+ |
|---|---|
| **Qualcomm RB3 Gen 2 / Thundercomm Rubik Pi 3** (QCS6490) | Closest: same Qualcomm family (Kryo CPU, Adreno GPU, Hexagon NPU ≈ 12 TOPS) — "the phone as a dev board" |
| **Orange Pi 5 / Radxa Rock 5B** (RK3588) | Similar league: 4× Cortex-A76 + 6 TOPS NPU; the phone's A720 cores are newer and its GPU stronger |
| **Raspberry Pi 5** | The phone is faster, especially on GPU (and NPU) |
| **Jetson Orin Nano** | Stronger than the phone for this workload (CUDA GPU + TensorRT) |

## 4. Why the phone

1. It is the only capable device we **own** tonight; the ESP32-S3 cannot segment.
2. Same category as a Pi, and level 1 (≥ 10 FPS, p95 < 150 ms) should be easy on its GPU → full FPS and latency points, possibly with a larger, more accurate model.
3. Its one weakness (energy measurement) has a documented, honest workaround.

## 5. Risks and how we handle them

| Risk | Handling |
|---|---|
| Meter reads charging current, not the model | 100 % battery, idle vs load difference, phone-reported power side by side, stated in the report |
| Thermal throttling after a few minutes | 10-min soak; report **sustained** FPS and max °C |
| GPU delegate silently falls back to CPU | Check the delegate log line; record which delegate ran |
| Benchmark tool gives no p95 | Decided in plan Task 2 (benchmark app with per-run times) |
| Jury questions a phone | Spec explicitly allows "smartphone en exécution locale"; declare model, chip, RAM, format |

## 6. What to declare in the report

`Xiaomi Redmi Note 14 Pro+ · Snapdragon 7s Gen 3 · <RAM> GB · TFLite FP16 (GPU delegate) · 640×640 · <model> · <MB>`

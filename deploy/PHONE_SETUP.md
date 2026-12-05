# Phone setup and timing-path decision (Task 2, gate 20:30)

Phone: Redmi Note 14 Pro+ (Snapdragon 7s Gen 3). **Status: NOT RUN YET.** Every `____` is filled
in by Wali from what the phone actually printed. No number in this file is a measurement until then.

Run all commands from the repo root, with the venv active (`deploy/requirements.txt`).

## 0. Models (laptop)

```powershell
python deploy/export_phone.py --weights yolo11n-seg.pt --data coco8-seg.yaml --out deploy/models
```

Writes `deploy/models/<stem>_fp16.tflite`, `<stem>_int8.tflite` and `results/model_complexity.csv`.
Repeat with the YOLO26n-seg weights for Gate 1, and with the final student + our data yaml.

## 1. USB debugging

- [ ] Settings → About phone → tap *OS version* 7× → Additional settings → Developer options →
      **USB debugging** on (Xiaomi: also **USB debugging (Security settings)**, needs a Mi account).
- [ ] `adb devices` lists the phone as `device` (not `unauthorized`):

```powershell
adb devices
adb shell getprop ro.product.model
adb shell getprop ro.board.platform
adb shell cat /proc/meminfo
```

| item | value |
|---|---|
| `ro.product.model` | ____ |
| `ro.board.platform` | ____ |
| MemTotal | ____ kB |
| Android version (`getprop ro.build.version.release`) | ____ |

## 2. benchmark_model binary

- [ ] Download the **Android arm64** `benchmark_model` from the LiteRT/TFLite performance
      measurement page (https://ai.google.dev/edge/litert/models/measurement, "native benchmark
      binary", `android_aarch64_benchmark_model`). Check the link on the page before use. Date/URL used: ____

```powershell
adb push android_aarch64_benchmark_model /data/local/tmp/benchmark_model
adb shell chmod +x /data/local/tmp/benchmark_model
adb push deploy/models/yolo11n-seg_fp16.tflite /data/local/tmp/m_fp16.tflite
```

## 3. First runs (GPU, then CPU)

```powershell
New-Item -ItemType Directory -Force results/raw
adb shell /data/local/tmp/benchmark_model --graph=/data/local/tmp/m_fp16.tflite --use_gpu=true --num_runs=300 --warmup_runs=30 --report_peak_memory_footprint=true > results/raw/bench_gpu.txt
adb shell /data/local/tmp/benchmark_model --graph=/data/local/tmp/m_fp16.tflite --use_gpu=false --num_threads=4 --num_runs=300 --warmup_runs=30 --report_peak_memory_footprint=true > results/raw/bench_cpu.txt
```

Then parse both into `results/bench_phone.csv`:

```powershell
python deploy/phone_bench.py --model deploy/models/yolo11n-seg_fp16.tflite --delegate gpu --from-file results/raw/bench_gpu.txt
python deploy/phone_bench.py --model deploy/models/yolo11n-seg_fp16.tflite --delegate cpu --from-file results/raw/bench_cpu.txt
```

**Replace the placeholder** `deploy/tests/data/bench_sample.txt` with a copy of
`results/raw/bench_gpu.txt`, update the expected numbers in
`deploy/tests/test_phone_bench.py::test_parse_summary_from_sample`, and run
`python -m pytest deploy/tests -m "not slow"`. If the parser misses a field in the real output, fix
`parse_summary` before anything else depends on it.

## 4. Decisions (write them here)

(a) Delegate. Look in `bench_gpu.txt` for the line
`Explicitly applied GPU delegate, and the model graph will be completely executed by the delegate.`
If instead it says the graph *will not* (or only partly) be executed by the delegate, the GPU is falling back to CPU for some ops.

| | GPU | CPU (4 threads) |
|---|---|---|
| Inference avg (ms) | ____ | ____ |
| FPS = 1000 / avg | ____ | ____ |
| Peak memory (MB) | ____ | ____ |
| Delegate line printed | ____ | n/a |

Chosen delegate: ____  (reason: ____)

(b) Per-run percentiles in the output? ____ (yes/no; quote the stat line: `count=... avg=... std=...`)

- **Yes** → `phone_bench.py` reads them from the stat line (`p50=`/`median=`/`p95=` keys).
- **No** → p50/p95 need a per-run source. Do **not** loop `--num_runs=1` (reloads the model each
  time). Use the TFLite benchmark Android app (APK) or a minimal app that logs per-frame ms, save one
  `<number> ms` per line and pass it with `--times-file`. Tool picked: ____ ; how per-run times are
  obtained: ____

## 5. Gate 1 numbers (post in the team chat)

| model (FP16, 640) | delegate | avg ms | FPS |
|---|---|---|---|
| YOLO11n-seg | ____ | ____ | ____ |
| YOLO26n-seg | ____ | ____ | ____ |

If both ≥ 25 FPS, M2 may train YOLO11s-seg as the student (more mAP, still level 1).

## 6. Real runs that follow (Tasks 3 to 5, needs the phone)

```powershell
# Task 3 step 5: 1,024 timed runs after 30 warm-ups, FP16, chosen delegate
python deploy/phone_bench.py --model deploy/models/<final>_fp16.tflite --runs 1024 --delegate gpu
# Task 4 step 5: battery 100 %, charger -> USB-C meter -> phone, fixed brightness, Wi-Fi/BT off
python deploy/phone_power.py --seconds 60 --tag idle
python deploy/phone_power.py --seconds 600 --tag load     # in a 2nd terminal, during a 600 s benchmark
python deploy/phone_power.py --energy-fps <sustained FPS> --meter-idle-w <W> --meter-load-w <W>
# Task 5: quantization loss (needs M2's eval/ evaluator and the split's COCO GT json)
python deploy/quant_loss.py --data <data.yaml> --split val --gt <val_coco.json> --fp32 <best.pt> --fp16 <best_fp16.tflite> --int8 <best_int8.tflite>
```

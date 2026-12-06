# Phone slot: final model R4 (P5 30 pts + Pareto 3 pts)

Models: `deploy/models/R4_final/best_fp16.tflite`, `best_int8_dynamic.tflite` (INT8 weights, float I/O; exported from R4_fmcp_long seed 0). Do NOT use `best_int8.tflite` (full integer): its scores quantize to 0, see `results/int8_full_check.json`.
Run from the repo root with the deploy venv (`.claude/worktrees/wali-deploy-6bda02/.venv/Scripts/python.exe`, alias `PY`).
Delete any old `results/bench_phone.csv` / `energy_phone.csv` first (the bench script appends).

```bash
adb devices                                     # phone listed as "device"
adb push deploy/tools/android_aarch64_benchmark_model /data/local/tmp/benchmark_model
adb shell chmod +x /data/local/tmp/benchmark_model
# battery 100 %, charger -> USB meter -> phone; note the meter W at idle (60 s)
PY deploy/phone_power.py --seconds 60 --tag idle
# in a 2nd terminal during the FP16 GPU run (thermal + phone W):  PY deploy/phone_power.py --seconds 300 --tag load
PY deploy/phone_bench.py --model deploy/models/R4_final/best_fp16.tflite --delegate gpu
PY deploy/phone_bench.py --model deploy/models/R4_final/best_int8_dynamic.tflite --delegate gpu
PY deploy/phone_bench.py --model deploy/models/R4_final/best_fp16.tflite --delegate cpu --threads 4
PY deploy/phone_bench.py --model deploy/models/R4_final/best_int8_dynamic.tflite --delegate cpu --threads 4
PY deploy/phone_power.py --energy-fps <FP16 GPU fps> --meter-idle-w <W> --meter-load-w <W>
PY deploy/phone_pareto.py                       # -> results/pareto.csv, figures/pareto.png (real)
python report/build_report.py                   # fills Tab. 9/11, Fig. 10 and the abstract
```

Photos for the report/pitch: the phone running the model, and the USB meter reading under load.
p50/p95 need a per-run log (`--times-file`); without it the report shows the benchmark_model mean as latency.

**Status 08:05:** `results/bench_phone.csv` already holds FP16 GPU/CPU (12.4 FPS, p95 86.1 ms on GPU → level 1) and the
full-integer `best_int8.tflite` (latency only: its accuracy collapses). Still to do on the phone: the two
`best_int8_dynamic.tflite` lines, the power/energy lines (+ max temperature), then `phone_pareto.py` and the report build.

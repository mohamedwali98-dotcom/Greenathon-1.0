# Board simulator figures (`sim/board_sim.py`, board data `sim/boards.yaml`)

- `boards_demo_frame.png` — still from the 2x2 split-screen demo (`sim/out/board_demo.mp4`, local only): the same drone feed segmented by YOLO11n-seg, each corner replayed at one board's speed (Jetson Orin Nano Super, Redmi Note 14 Pro+, Raspberry Pi 5, ESP32-S3) with its card: runtime, chip, memory, FPS and jury level, latency, W, J/image, FPS/W, and how many feed frames it lags. ESP32-S3 shows boxes only (ESP-DL has no segmentation).
- `boards_comparison.png` — FPS (log) with the jury FPS level per category, and energy per image (log). Light blue = estimated (docs/HARDWARE_SELECTION.md), green = measured; the phone row switches to measured after the phone benchmark.

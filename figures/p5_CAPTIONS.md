# P5 four-board simulation figures

| Image | Caption | Command |
|---|---|---|
| `p5_boards_4up.png` | Final model (YOLO11n-seg R4_final, 2.86 M params, 9.9 GFLOPs, 640×640) on four boards covering the three jury categories: ESP32-S3 N16R8 (microcontroller, ESP-DL INT8), Raspberry Pi 5 8 GB (SBC, NCNN), Jetson Orin Nano Super 8 GB (embedded GPU, TensorRT FP16), and a Snapdragon 7-class smartphone (SBC/smartphone, TFLite GPU FP16). Each quadrant shows only the drone's nadir camera view, rendered in Blender (Cycles) at 5 m AGL over the densest litter strip of the Rejiche Beach scene. The masks are real R4 predictions on those frames (CPU, conf 0.25). Board figures (FPS and level, p50/p95, RAM, model size, W, J/image, FPS/W, temperature, quantization mAP loss) are **estimates** scaled by FLOPs from the public benchmarks cited in `sim/boards.json`, not measurements. Points use the challenge's per-category scale. | `D:/blender/blender.exe -b Cad/blender_rejiche_beach/rejiche_beach_sim.blend -P sim/blender_camera_frames.py -- 20`, then `python sim/boards_4up.py` |

Live version: `sim/boards_4up/index.html` (one self-contained file; the four quadrants animate at each board's latency distribution).

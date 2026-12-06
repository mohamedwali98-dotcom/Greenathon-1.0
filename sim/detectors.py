"""Pluggable detectors for the simulated mission.

Contract (what any detector must do):
    detect(frame, truth=None) -> list[Detection]
      frame : 640x640x3 uint8 BGR image (nadir, as rendered by fly_mission.render_frame)
      truth : the TRUE geo.Pose of the camera. Only the mock detector may use it; real
              detectors must ignore it.
      Detection.u, .v = object centre in frame pixels (continuous coords, origin top-left);
      .label = class name (matched to the world's class names by prefix, case-insensitive,
      so "Cardboar" matches "Cardboard"); .score in [0, 1]; .w_px/.h_px = box size.
    Optional attribute `last_latency_s`: if a detector sets it after each call (e.g. the
    phone reports its own on-device time), fly() uses it instead of the laptop wall time.

Adapters:
- GroundTruthDetector: mock from the world's ground truth (for tests and the demo).
- UltralyticsDetector: an Ultralytics .pt/.onnx/ncnn model on the laptop.
- Phone (Wali's deploy/ TFLite app): write a small class with the same `detect` method that
  sends the JPEG-encoded frame to the phone and parses its reply into Detections. See README.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geo import Camera, Pose, gsd_m, local_to_pixel


@dataclass
class Detection:
    label: str
    score: float
    u: float
    v: float
    w_px: float = 0.0
    h_px: float = 0.0


class GroundTruthDetector:
    """Mock: projects ground-truth objects into the frame from the TRUE pose.

    recall: probability an in-view, big-enough object is reported.
    px_sigma: centroid noise (px), stands in for mask/box error.
    min_px: minimum detectable size in px (literature: ~4-5 px x GSD).
    latency_s: if set, reported as the board's per-frame latency (stand-in until the phone
               numbers exist); otherwise fly() measures the (meaningless) laptop wall time.
    """

    def __init__(self, world, cam: Camera, recall: float = 0.9, px_sigma: float = 2.0,
                 min_px: float = 4.0, seed: int = 0, latency_s: float | None = None):
        self.last_latency_s = latency_s
        self.world, self.cam = world, cam
        self.recall, self.px_sigma, self.min_px = recall, px_sigma, min_px
        self.rng = np.random.default_rng(seed)
        o = world.objects
        self._e = np.array([x["e"] for x in o], float)
        self._n = np.array([x["n"] for x in o], float)
        self._size = np.array([x["size_m"] for x in o], float)
        self._cls = [world.classes[x["cls"]] for x in o]

    def detect(self, frame: np.ndarray, truth: Pose | None = None) -> list[Detection]:
        if truth is None:
            raise ValueError("GroundTruthDetector needs the true pose")
        if not len(self._e):
            return []
        u, v = local_to_pixel(self._e, self._n, truth, self.cam)
        size_px = self._size / gsd_m(truth.alt, self.cam)
        h, w = frame.shape[:2]
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (size_px >= self.min_px)
        ok &= self.rng.random(len(u)) < self.recall
        out = []
        for i in np.flatnonzero(ok):
            du, dv = self.rng.normal(0.0, self.px_sigma, 2) if self.px_sigma else (0.0, 0.0)
            out.append(Detection(self._cls[i], float(self.rng.uniform(0.5, 1.0)),
                                 float(u[i] + du), float(v[i] + dv), float(size_px[i]), float(size_px[i])))
        return out


class UltralyticsDetector:
    """Laptop adapter for an Ultralytics model (.pt, ONNX or NCNN folder). Not unit-tested:
    needs `pip install ultralytics` and real weights from train/ (Ayoub)."""

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO  # lazy: not needed for the mock mission

        self.model, self.conf, self.imgsz = YOLO(weights), conf, imgsz
        self.last_latency_s = None

    def detect(self, frame: np.ndarray, truth: Pose | None = None) -> list[Detection]:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        self.last_latency_s = sum(r.speed.values()) / 1000.0
        out = []
        for (cx, cy, bw, bh), c, s in zip(r.boxes.xywh.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            out.append(Detection(r.names[int(c)], float(s), cx, cy, bw, bh))
        return out

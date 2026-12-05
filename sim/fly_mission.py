"""Plan and fly a boustrophedon (lawnmower) survey over the virtual beach.

Each frame is rendered from the TRUE pose (with altitude/yaw jitter and motion blur) and
logged with a NOISY telemetry pose (GPS Gauss-Markov error, baro error, compass noise),
which is what the georeferencing in litter_map.py has to live with.

Protocol (WINNING_PLAN §2.8): nadir, <= 2 m/s, >= 60 % side and >= 75 % front overlap.
Swarm: the area is split into N strips, one drone per strip, all feeding the same map.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from geo import Camera, Pose, footprint_m, gsd_m, pixel_to_local, spacing_m

MAX_SPEED = 2.0
MIN_SIDE, MIN_FRONT = 0.60, 0.75


@dataclass
class MissionConfig:
    alt: float = 5.0
    speed: float = 2.0             # m/s
    side: float = 0.60             # side overlap
    front: float = 0.75            # front overlap
    n_drones: int = 1
    gps_sigma_h: float = 0.75      # m, per axis; ~95 % of errors within +-1.5 m
    gps_sigma_v: float = 0.25      # m; ~95 % within +-0.5 m
    gps_tau_s: float = 60.0        # correlation time of the GNSS error
    alt_jitter: float = 0.15       # m, true altitude wobble around the plan
    yaw_jitter_deg: float = 2.0    # true heading wobble
    yaw_noise_deg: float = 1.0     # compass error in telemetry
    exposure_s: float = 1 / 250
    cam: Camera = field(default_factory=Camera)
    seed: int = 0


@dataclass
class FrameRecord:
    drone: int
    t: float
    true_pose: Pose
    tel_pose: Pose
    detections: list
    infer_s: float


@dataclass
class MissionLog:
    cfg: MissionConfig
    frames: list[FrameRecord]
    area_m2: float
    duration_s: float
    path_m: float
    fps_needed: float              # frames per second each drone must process to keep up


def _stops(lo: float, hi: float, foot: float, step: float) -> np.ndarray:
    """Centres of frames covering [lo, hi] with footprint `foot`, at most `step` apart."""
    span = hi - lo
    if span <= foot:
        return np.array([(lo + hi) / 2])
    k = math.ceil((span - foot) / step - 1e-9) + 1
    return np.linspace(lo + foot / 2, hi - foot / 2, k)


def plan_lawnmower(rect, alt: float, cam: Camera, side: float, front: float) -> list[Pose]:
    """rect = (e_min, n_min, e_max, n_max). East-west lines, north to south, alternating."""
    e0, n0, e1, n1 = rect
    fw, fh = footprint_m(alt, cam)  # fw across track, fh along track (image up = heading)
    lines = _stops(n0, n1, fw, spacing_m(fw, side))[::-1]
    es = _stops(e0, e1, fh, spacing_m(fh, front))
    poses = []
    for i, n in enumerate(lines):
        east = i % 2 == 0
        for e in (es if east else es[::-1]):
            poses.append(Pose(float(e), float(n), alt, 90.0 if east else 270.0))
    return poses


def split_strips(rect, n: int) -> list[tuple]:
    """Split the area into n north-south stacked strips (one per drone)."""
    e0, n0, e1, n1 = rect
    edges = np.linspace(n1, n0, n + 1)
    return [(e0, float(edges[i + 1]), e1, float(edges[i])) for i in range(n)]


def render_frame(world, pose: Pose, cam: Camera, blur_px: float = 0.0) -> np.ndarray:
    """Nadir view from `pose`: frame pixel -> local metres -> world raster pixel."""
    src = np.float32([[0, 0], [1, 0], [0, 1]])
    e, n = pixel_to_local(src[:, 0] + 0.5, src[:, 1] + 0.5, pose, cam)
    dst = np.float32(np.stack([e / world.gsd - 0.5, -n / world.gsd - 0.5], 1))
    m = cv2.getAffineTransform(src, dst)
    frame = cv2.warpAffine(world.raster, m, (cam.image_w, cam.image_h),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    k = int(round(blur_px))
    if k >= 2:  # motion along the heading = image vertical axis
        frame = cv2.filter2D(frame, -1, np.full((k, 1), 1.0 / k, np.float32))
    return frame


class _GaussMarkov:
    def __init__(self, sigma: float, tau: float, rng, dim: int):
        self.sigma, self.tau, self.rng = sigma, tau, rng
        self.x = rng.normal(0.0, sigma, dim) if sigma else np.zeros(dim)

    def step(self, dt: float) -> np.ndarray:
        if self.sigma:
            phi = math.exp(-dt / self.tau)
            self.x = phi * self.x + self.sigma * math.sqrt(1 - phi * phi) * self.rng.normal(0, 1, self.x.shape)
        return self.x


def fly(world, cfg: MissionConfig, detector, rect=None, on_frame=None) -> MissionLog:
    """Fly every drone over its strip; `on_frame(record, frame)` is called per frame (video)."""
    if cfg.speed > MAX_SPEED:
        raise ValueError(f"speed {cfg.speed} m/s > protocol max {MAX_SPEED} m/s")
    if cfg.side < MIN_SIDE or cfg.front < MIN_FRONT:
        raise ValueError("overlap below protocol (side >= 60 %, front >= 75 %)")
    w_m, h_m = world.size_m
    rect = rect or (0.0, -h_m, w_m, 0.0)
    rng = np.random.default_rng(cfg.seed)
    cam = cfg.cam
    frames, durations, path = [], [], 0.0
    for d, strip in enumerate(split_strips(rect, cfg.n_drones)):
        gps_h = _GaussMarkov(cfg.gps_sigma_h, cfg.gps_tau_s, rng, 2)
        gps_v = _GaussMarkov(cfg.gps_sigma_v, cfg.gps_tau_s, rng, 1)
        t, prev = 0.0, None
        for p in plan_lawnmower(strip, cfg.alt, cam, cfg.side, cfg.front):
            dt = 0.0 if prev is None else math.hypot(p.e - prev.e, p.n - prev.n) / cfg.speed
            t += dt
            path += dt * cfg.speed
            prev = p
            true = Pose(p.e, p.n, p.alt + rng.normal(0, cfg.alt_jitter) if cfg.alt_jitter else p.alt,
                        p.yaw_deg + (rng.normal(0, cfg.yaw_jitter_deg) if cfg.yaw_jitter_deg else 0.0))
            eh, ev = gps_h.step(dt), gps_v.step(dt)
            tel = Pose(true.e + eh[0], true.n + eh[1], true.alt + ev[0],
                       true.yaw_deg + (rng.normal(0, cfg.yaw_noise_deg) if cfg.yaw_noise_deg else 0.0))
            blur = cfg.speed * cfg.exposure_s / gsd_m(true.alt, cam)
            frame = render_frame(world, true, cam, blur)
            t0 = time.perf_counter()
            dets = detector.detect(frame, truth=true)
            infer = time.perf_counter() - t0
            if getattr(detector, "last_latency_s", None) is not None:
                infer = detector.last_latency_s
            rec = FrameRecord(d, t, true, tel, dets, infer)
            frames.append(rec)
            if on_frame:
                on_frame(rec, frame)
        durations.append(t)
    _, fh = footprint_m(cfg.alt, cam)
    area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    return MissionLog(cfg, frames, area, max(durations), path, cfg.speed / spacing_m(fh, cfg.front))

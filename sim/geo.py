"""Camera and map geometry for the simulated survey.

Conventions (see PLAN.md):
- local frame = East/North metres from the anchor GCP;
- yaw = degrees clockwise from north, the top of the image points along the heading;
- pixel (u, v): u to the right, v down, origin top-left.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EARTH_R = 6_378_137.0  # WGS84 equatorial radius, m


@dataclass(frozen=True)
class Camera:
    sensor_width_mm: float = 6.4
    focal_mm: float = 5.0
    image_w: int = 640
    image_h: int = 640


@dataclass(frozen=True)
class Pose:
    e: float
    n: float
    alt: float
    yaw_deg: float


def gsd_m(alt: float, cam: Camera) -> float:
    """Ground sample distance, m/px: H * sensor_width / (image_width * f)."""
    return alt * cam.sensor_width_mm / (cam.image_w * cam.focal_mm)


def footprint_m(alt: float, cam: Camera) -> tuple[float, float]:
    g = gsd_m(alt, cam)
    return g * cam.image_w, g * cam.image_h


def spacing_m(footprint: float, overlap: float) -> float:
    """Distance between neighbouring lines (side) or photos (front) for an overlap fraction."""
    return footprint * (1.0 - overlap)


def pixel_to_local(u, v, pose: Pose, cam: Camera):
    g = gsd_m(pose.alt, cam)
    right = (np.asarray(u, float) - cam.image_w / 2) * g
    fwd = -(np.asarray(v, float) - cam.image_h / 2) * g
    c, s = math.cos(math.radians(pose.yaw_deg)), math.sin(math.radians(pose.yaw_deg))
    return pose.e + right * c + fwd * s, pose.n - right * s + fwd * c


def local_to_pixel(e, n, pose: Pose, cam: Camera):
    g = gsd_m(pose.alt, cam)
    de, dn = np.asarray(e, float) - pose.e, np.asarray(n, float) - pose.n
    c, s = math.cos(math.radians(pose.yaw_deg)), math.sin(math.radians(pose.yaw_deg))
    right = de * c - dn * s
    fwd = de * s + dn * c
    return right / g + cam.image_w / 2, -fwd / g + cam.image_h / 2


def local_to_wgs84(e, n, lat0: float, lon0: float):
    lat = lat0 + np.degrees(np.asarray(n, float) / EARTH_R)
    lon = lon0 + np.degrees(np.asarray(e, float) / (EARTH_R * math.cos(math.radians(lat0))))
    return lat, lon


def wgs84_to_local(lat, lon, lat0: float, lon0: float):
    n = np.radians(np.asarray(lat, float) - lat0) * EARTH_R
    e = np.radians(np.asarray(lon, float) - lon0) * EARTH_R * math.cos(math.radians(lat0))
    return e, n

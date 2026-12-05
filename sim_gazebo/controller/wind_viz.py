#!/usr/bin/env python3
"""Shows the wind in the Gazebo window and keeps the camera on the drone.

5 Hz: a 5 x 5 block of arrows at the drone's height that drift with the air (speed and direction
include gusts/turbulence), coloured green (calm) -> yellow -> red (>= 15 m/s).
Separate process from the controller on purpose: gz service calls block while holding the Python
GIL, and a busy GUI can take long to answer - in the controller that would stall the flight loop.
Reads drone position + current wind from the controller's API (127.0.0.1:8765).
"""
import json
import math
import time
import urllib.request

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.cameratrack_pb2 import CameraTrack
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.transport13 import Node

API = "http://127.0.0.1:8765/api/state"
MODEL = "greenathon_quad"
GRID = 2.5          # arrow spacing [m]
FOLLOW_OFFSET = (-1.1, -1.1, 0.55)  # camera position relative to the drone [m] (close: the drone is 15 cm)


def clip(v, lo, hi):
    return max(lo, min(hi, v))


def add_arrow(m, c, u, length):
    """Arrow centred at c pointing along horizontal unit vector u, drawn as two crossed flat arrows
    (horizontal + vertical) so it shows from any camera angle; both windings (no back-face culling)."""
    ux, uy = u
    w, hw, hl = 0.05 * length + 0.02, 0.18 * length + 0.05, 0.35 * length
    tail, neck, tip = -length / 2, length / 2 - hl, length / 2
    for n in ((-uy, ux, 0.0), (0.0, 0.0, 1.0)):
        def pt(a, b):   # a along the arrow from its centre, b across it along n
            return (c[0] + ux * a + n[0] * b, c[1] + uy * a + n[1] * b, c[2] + n[2] * b)
        tris = [(pt(tail, -w), pt(neck, -w), pt(neck, w)),
                (pt(tail, -w), pt(neck, w), pt(tail, w)),
                (pt(neck, -hw), pt(tip, 0), pt(neck, hw))]
        for tri in tris:
            for v in tri + tri[::-1]:
                p = m.point.add()
                p.x, p.y, p.z = v


def set_color(m, r, g, b):
    for col in (m.material.ambient, m.material.diffuse, m.material.emissive):
        col.r, col.g, col.b, col.a = r, g, b, 1.0


def follow(pub):
    """Camera follows and looks at the drone (re-sent periodically: the drone is re-created on every reset).
    Gains 1: the default /gui/follow gain (0.01 per GUI frame) falls metres behind at survey speed."""
    msg = CameraTrack()
    msg.track_mode = CameraTrack.FOLLOW_LOOK_AT
    msg.follow_target.name = msg.track_target.name = MODEL
    msg.follow_offset.x, msg.follow_offset.y, msg.follow_offset.z = FOLLOW_OFFSET
    msg.follow_pgain = msg.track_pgain = 1.0
    pub.publish(msg)


def arrows_msg(pos, wx, wy, drift):
    speed = math.hypot(wx, wy)
    mv = Marker_V()
    m = mv.marker.add()
    m.ns, m.id, m.type = "wind", 1, Marker.TRIANGLE_LIST
    if speed < 0.2:
        m.action = Marker.DELETE_MARKER
        return mv
    m.action = Marker.ADD_MODIFY
    ux, uy = wx / speed, wy / speed
    length = clip(0.12 * speed, 0.4, 1.8)
    px, py, pz = pos
    # world-fixed grid (arrows don't jump with the drone), shifted along the wind by `drift`
    gx, gy = round(px / GRID) * GRID, round(py / GRID) * GRID
    for i in range(-2, 3):
        for j in range(-2, 3):
            add_arrow(m, (gx + i * GRID + ux * drift, gy + j * GRID + uy * drift, max(pz, 0.3)), (ux, uy), length)
    f = clip(speed / 15.0, 0.0, 1.0)
    set_color(m, min(1.0, 2 * f), min(1.0, 2 * (1 - f)), 0.1)
    return mv


def main():
    node = Node()
    track = node.advertise("/gui/track", CameraTrack)
    seq, drift, last, last_follow = 0, 0.0, time.time(), 0.0
    sample = None
    while True:
        time.sleep(0.2)
        now = time.time()
        if now - last_follow > 5.0:
            follow(track)
            last_follow = now
        try:
            s = json.load(urllib.request.urlopen(f"{API}?since={seq}", timeout=2))
        except OSError:
            continue   # controller not up (yet)
        if s["seq"] < seq:   # controller restarted
            seq = 0
        if s["samples"]:
            sample, seq = s["samples"][-1], s["samples"][-1]["seq"]
        if sample is None:
            continue
        wx, wy = sample["wx"], sample["wy"]
        drift = (drift + math.hypot(wx, wy) * (now - last)) % GRID
        last = now
        node.request("/marker_array", arrows_msg((sample["x"], sample["y"], sample["z"]), wx, wy, drift),
                     Marker_V, Boolean, 1000)


if __name__ == "__main__":
    main()

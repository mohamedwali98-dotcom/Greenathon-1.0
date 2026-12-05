#!/usr/bin/env python3
"""Fallback lawnmower plan generator (the sim/ planner may also write the same CSV contract).

    python sim_gazebo/tools/make_mission.py [--width 16 --length 30 --alt 5 --speed 1.5
                                             --side-overlap 0.6 --out sim_gazebo/missions/survey.csv]
Prints lanes, spacing, footprint, path length and the camera period for the front overlap.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fc import mission as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=16.0, help="strip width across lanes (y) [m]")
    ap.add_argument("--length", type=float, default=30.0, help="lane length along x [m]")
    ap.add_argument("--alt", type=float, default=5.0)
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--side-overlap", type=float, default=0.6)
    ap.add_argument("--front-overlap", type=float, default=0.75)
    ap.add_argument("--x0", type=float, default=2.0)
    ap.add_argument("--y0", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "missions", "survey.csv"))
    a = ap.parse_args()
    wps = M.lawnmower(a.width, a.length, a.alt, a.speed, side_overlap=a.side_overlap, origin=(a.x0, a.y0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    M.write_csv(a.out, wps)
    fw, fh = M.footprint(a.alt)
    lanes = len(wps) // 2
    path = sum(math.dist((p.x, p.y), (q.x, q.y)) for p, q in zip(wps, wps[1:]))
    print(f"{len(wps)} waypoints, {lanes} lanes, spacing {(wps[2].y - wps[0].y) if lanes > 1 else 0:.2f} m, "
          f"footprint {fw:.2f} x {fh:.2f} m, path {path:.0f} m, "
          f"camera period for {a.front_overlap:.0%} front overlap <= {fh * (1 - a.front_overlap) / a.speed:.2f} s -> {a.out}")


if __name__ == "__main__":
    main()

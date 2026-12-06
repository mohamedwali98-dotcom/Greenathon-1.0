#!/usr/bin/env python3
"""Fly the survey CSV once in the running Gazebo sim (started by run.sh --mission), via the HTTP API.

    python3 tools/run_mission.py [--csv missions/survey.csv] [--wind 4] [--step-x 2] [--log ...] [--gains JSON]
Sets the wind (blowing towards +y, i.e. across the lanes, gust = 40 %, turbulence sigma = 15 % of the mean),
starts the mission, prints phase changes, waits for the landing, then copies the nadir-camera frames
taken in flight (straight from the gz camera topic) to sim_gazebo/out/frames/ with frames.csv
(file, sim time, drone x, y, z, yaw) so the detector / georeferencing can use them.
"""
import argparse
import csv
import json
import math
import os
import shutil
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..")
API = "http://127.0.0.1:8765/api"
MODEL = "greenathon_quad"


def call(kind, body=None, timeout=10):
    url = f"{API}/{kind}"
    req = url if body is None else urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


class FrameSaver:
    """Saves the nadir-camera images (gz topic) taken while airborne, with sim time and drone pose."""

    def __init__(self, out_dir):
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.transport13 import Node
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir)
        self.out, self.kept, self.pose, self.rows = out_dir, 0, None, []
        self.node = Node()
        self.node.subscribe(Odometry, f"/model/{MODEL}/odometry", self.on_odom)
        self.node.subscribe(Image, f"/{MODEL}/nadir_camera", self.on_image)
        self.chase_dir, self.chase_n = os.path.join(out_dir, "..", os.path.basename(out_dir) + "_chase"), 0
        if os.path.isdir(self.chase_dir):
            shutil.rmtree(self.chase_dir)
        os.makedirs(self.chase_dir)
        self.node.subscribe(Image, f"/{MODEL}/chase_camera", self.on_chase)

    def on_chase(self, msg):
        """Chase-camera frames for the pitch video (whole flight)."""
        from PIL import Image as PILImage
        PILImage.frombytes("RGB", (msg.width, msg.height), msg.data).save(
            os.path.join(self.chase_dir, f"chase_{self.chase_n:05d}.jpg"), quality=88)
        self.chase_n += 1

    def on_odom(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        self.pose = (p.x, p.y, p.z, math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))))

    def on_image(self, msg):
        from PIL import Image as PILImage
        if self.pose is None or self.pose[2] < 1.0:     # on the ground / taking off
            return
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        name = f"frame_{self.kept:04d}.jpg"
        PILImage.frombytes("RGB", (msg.width, msg.height), msg.data).save(os.path.join(self.out, name), quality=90)
        self.rows.append([name, round(t, 3)] + [round(v, 3) for v in self.pose])
        self.kept += 1

    def close(self):
        with open(os.path.join(self.out, "frames.csv"), "w", newline="") as fh:
            wr = csv.writer(fh, lineterminator="\n")
            wr.writerow(["file", "t_sim", "x", "y", "z", "yaw_deg"])
            wr.writerows(self.rows)


def wait_api(seconds=60):
    for _ in range(seconds * 2):
        try:
            s = call("state?since=999999999")
            if s["sim_t"] > 0.5:
                return s
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(0.5)
    raise SystemExit("controller / sim not up")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(SIM, "missions", "survey.csv"))
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--step-x", type=float, default=2.0)
    ap.add_argument("--log", default=os.path.abspath(os.path.join(SIM, "..", "results", "gazebo_mission_log.csv")))
    ap.add_argument("--frames-out", default=os.path.join(SIM, "out", "frames"))
    ap.add_argument("--gains", help='JSON gain overrides, e.g. the "before" PID: '
                    '{"common": {"ff": 0, "kb": 0, "d_tau_pos": 0, "d_tau_att": 0}}')
    a = ap.parse_args()

    wait_api()
    cam = FrameSaver(a.frames_out)
    if a.gains:
        call("gains", json.loads(a.gains))
    w = a.wind
    call("wind", {"speed": w, "dir_deg": 90.0, "gust": 0.4 * w, "gust_period": 5.0, "turb": 0.15 * w})
    t_wall = time.time()
    r = call("mission", {"csv": os.path.abspath(a.csv), "step_x": a.step_x, "log": a.log})
    if not r.get("ok"):
        raise SystemExit(f"mission rejected: {r}")
    print(f"mission started: {r['waypoints']} waypoints, planned {r['duration']:.0f} s sim time, wind {w} m/s", flush=True)
    phase, track, t_mission0 = None, [], None
    deadline = time.time() + 3 * r["duration"] + 120
    seq = 0
    while time.time() < deadline:
        time.sleep(0.5)
        s = call(f"state?since={seq}")
        for smp in s["samples"]:
            seq = smp["seq"]
            if smp["phase"] != "manual":
                track.append((smp["t"], smp["x"], smp["y"], smp["z"], smp["yaw"]))
        m = s["mission"]
        if m and m["phase"] != phase:
            phase = m["phase"]
            print(f"  [{s['sim_t']:7.1f} s sim, {time.time() - t_wall:6.1f} s wall] {phase}", flush=True)
        if m and m["done"]:
            break
    else:
        raise SystemExit("mission timed out")
    time.sleep(1.0)
    rtf = (track[-1][0] - track[0][0]) / (time.time() - t_wall) if track else 0
    print(f"landed. log -> {a.log}  (real-time factor ~{rtf:.2f})", flush=True)

    cam.close()
    print(f"{cam.kept} airborne camera frames -> {a.frames_out}", flush=True)

if __name__ == "__main__":
    main()
    # exit without interpreter teardown: gz-transport camera callbacks can still fire while Python shuts down,
    # which aborts the process (pybind11 GIL check) after the mission finished; everything is written by now
    os._exit(0)

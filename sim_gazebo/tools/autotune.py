#!/usr/bin/env python3
"""Auto-tune the cascaded PID gains in the running Gazebo sim (run inside WSL, stack must be up).

Ported from CAO 14.0 for our drone: hover at 5 m (inside the survey band), 6 m/s gusty crosswind test.

Loop by loop (attitude -> position -> altitude -> yaw) a log-space pattern search tries
gain x/÷ step, keeps any change that lowers the cost of that loop's flight test, and shrinks
the step when nothing helps. Every test is flown in Gazebo (sim sped up to --rtf).
Unstable trials get a large cost and the drone is respawned.

    python3 tools/autotune.py [--rtf 4] [--rounds 3] [--no-save]
Best gains are applied live and written to controller/gains.json (same as "Save gains").
"""
import argparse
import json
import math
import time
import urllib.error
import urllib.request

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.physics_pb2 import Physics
from gz.transport13 import Node

API = "http://localhost:8765/api"
WORLD = "beach_survey"
HOVER = {"x": 0.0, "y": 0.0, "z": 5.0, "yaw_deg": 0.0}
CALM = {"speed": 0.0, "gust": 0.0, "turb": 0.0}
UNSTABLE = 1000.0
LIMITS = {  # keep the search inside the UI slider ranges
    "altitude": {"kp": 15, "ki": 5, "kd": 10}, "position": {"kp": 10, "ki": 2, "kd": 10},
    "attitude": {"kp": 150, "ki": 30, "kd": 40}, "yaw": {"kp": 30, "ki": 5, "kd": 15},
}


def call(req, timeout):
    """HTTP call to the controller; if the sim is restarted meanwhile, wait for it (up to 2 min)."""
    for attempt in range(60):
        try:
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.URLError:
            if attempt == 0:
                print("  controller not reachable - waiting for the sim to come back...", flush=True)
            time.sleep(2)
    raise SystemExit("controller at http://localhost:8765 is not running - start run.ps1 first")


def post(kind, data=None):
    req = urllib.request.Request(f"{API}/{kind}", json.dumps(data or {}).encode(),
                                 {"Content-Type": "application/json"})
    return call(req, 30)


def state(since=0):
    return call(f"{API}/state?since={since}", 10)


def fly(seconds):
    """Wait `seconds` of SIM time and return the samples logged meanwhile (abort early if unstable)."""
    s = state()
    seq = s["samples"][-1]["seq"] if s["samples"] else 0
    t0, out = None, []
    while True:
        time.sleep(0.15)
        new = state(seq)["samples"]
        if not new:
            continue
        seq = new[-1]["seq"]
        out += new
        t0 = out[0]["t"] if t0 is None else t0
        last = out[-1]
        if unstable(last) or last["t"] - t0 >= seconds:
            return out


def unstable(r):
    return (max(abs(r["roll"]), abs(r["pitch"])) > 40 or r["z"] < 1.0
            or math.hypot(r["x"] - r["sx"], r["y"] - r["sy"]) > 8 or abs(r["z"] - r["sz"]) > 4)


def ensure_hover():
    """Bring the drone to a steady hover at HOVER; respawn if it can't get there."""
    post("wind", CALM)
    post("setpoint", HOVER)
    for attempt in range(2):
        s = fly(4.0)
        r = s[-1]
        if (not unstable(r) and math.hypot(r["x"], r["y"]) < 0.3 and abs(r["z"] - HOVER["z"]) < 0.3
                and max(abs(r["roll"]), abs(r["pitch"])) < 3):
            return True
        for _ in range(3):
            if post("reset").get("ok"):
                break
        fly(9.0)   # takeoff after respawn
    return False


def iae(s, key, target_key):
    """Mean absolute tracking error (time-weighted by uniform 50 Hz samples)."""
    return sum(abs(r[key] - r[target_key]) for r in s) / len(s)


def chatter(s):
    """Mean rotor-speed change between samples: penalises oscillation/noise (rad/s)."""
    return sum(sum(abs(a - b) for a, b in zip(r1["w"], r0["w"])) for r0, r1 in zip(s, s[1:])) / max(len(s) - 1, 1)


def overshoot(s, key, start, target):
    sign = 1 if target >= start else -1
    return max(0.0, max((r[key] - target) * sign for r in s))


# ---- one flight test per loop; each returns a cost (lower is better) ----
def test_attitude_position():
    cost = 0.0
    for x0, x1 in ((0.0, 2.0), (2.0, 0.0)):
        post("setpoint", {"x": x1})
        s = fly(6.0)
        if unstable(s[-1]):
            return UNSTABLE
        cost += (iae(s, "x", "sx") + 2 * overshoot(s, "x", x0, x1)
                 + 0.05 * (iae(s, "roll", "roll_d") + iae(s, "pitch", "pitch_d"))
                 + 0.02 * chatter(s))
    return cost


def test_wind():
    post("wind", {"speed": 6.0, "dir_deg": 90.0, "gust": 2.0, "gust_period": 6.0, "turb": 0.5})
    s = fly(12.0)
    post("wind", CALM)
    if unstable(s[-1]):
        return UNSTABLE
    s = s[len(s) // 4:]   # skip the first gust onset, score the steady disturbance rejection
    rms = math.sqrt(sum((r["x"] - r["sx"]) ** 2 + (r["y"] - r["sy"]) ** 2 for r in s) / len(s))
    return 2 * rms + 0.02 * chatter(s)


def test_altitude():
    cost = 0.0
    for z0, z1 in ((5.0, 6.0), (6.0, 5.0)):
        post("setpoint", {"z": z1})
        s = fly(5.0)
        if unstable(s[-1]):
            return UNSTABLE
        cost += iae(s, "z", "sz") + 2 * overshoot(s, "z", z0, z1) + 0.02 * chatter(s)
    return cost


def test_yaw():
    cost = 0.0
    for y0, y1 in ((0.0, 45.0), (45.0, 0.0)):
        post("setpoint", {"yaw_deg": y1})
        s = fly(5.0)
        if unstable(s[-1]):
            return UNSTABLE
        cost += (iae(s, "yaw", "yaw_d") + 2 * overshoot(s, "yaw", y0, y1)) / 45.0 + 0.02 * chatter(s)
        cost += 0.1 * max(max(abs(r["roll"]), abs(r["pitch"])) for r in s)   # yaw must not tilt the drone
    return cost


STAGES = [  # (loop to tune, tests that score it)
    ("attitude", [test_attitude_position]),
    ("position", [test_attitude_position, test_wind]),
    ("altitude", [test_altitude]),
    ("yaw", [test_yaw]),
]


def evaluate(gains, tests):
    post("gains", gains)
    if not ensure_hover():
        return UNSTABLE
    return sum(t() for t in tests)


def tune_loop(gains, loop, tests, rounds):
    best = evaluate(gains, tests)
    print(f"[{loop}] start {gains[loop]}  cost {best:.3f}", flush=True)
    step = 1.6
    for rnd in range(rounds):
        improved = False
        for k in ("kp", "kd", "ki"):
            for factor in (step, 1 / step):
                trial = json.loads(json.dumps(gains))
                trial[loop][k] = round(min(max(gains[loop][k] * factor, 1e-3), LIMITS[loop][k]), 4)
                if trial[loop][k] == gains[loop][k]:
                    continue
                c = evaluate(trial, tests)
                tag = "keep" if c < best else "    "
                print(f"[{loop}] r{rnd} {k}={trial[loop][k]:<8} cost {c:8.3f} {tag}", flush=True)
                if c < best:
                    best, gains, improved = c, trial, True
                    break   # move on from this gain once one direction helps
        if not improved:
            step = math.sqrt(step)   # refine: 1.6 -> 1.26 -> 1.12
    post("gains", gains)
    post("save")   # keep progress if a later stage is interrupted
    print(f"[{loop}] best {gains[loop]}  cost {best:.3f}  (saved)", flush=True)
    return gains


def set_rtf(node, rtf):
    req = Physics()
    req.max_step_size = 0.001
    req.real_time_factor = rtf
    ok, rep = node.request(f"/world/{WORLD}/set_physics", req, Physics, Boolean, 3000)
    return ok and rep.data


def score_all(gains):
    post("gains", gains)
    if not ensure_hover():
        return {"unstable": True}
    return {t.__name__: round(t(), 3) for t in (test_attitude_position, test_wind, test_altitude, test_yaw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtf", type=float, default=1.0,
                    help="sim speed-up while tuning (only use >1 if the CPU is otherwise idle)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    node = Node()
    post("arm", {"armed": True})   # our controller starts disarmed
    start = state()["gains"]
    print("rtf set:", set_rtf(node, args.rtf), flush=True)
    t0 = time.time()
    try:
        before = score_all(start)
        gains = json.loads(json.dumps(start))
        for loop, tests in STAGES:
            gains = tune_loop(gains, loop, tests, args.rounds)
        after = score_all(gains)
    finally:
        post("wind", CALM)
        post("setpoint", HOVER)
        print("rtf restored:", set_rtf(node, 1.0), flush=True)
    print("\nbefore:", json.dumps(start), "\n       ", before)
    print("after: ", json.dumps(gains), "\n       ", after)
    print(f"tuning took {(time.time() - t0) / 60:.1f} min")
    if not args.no_save:
        post("gains", gains)
        post("save")
        print("saved to controller/gains.json")


if __name__ == "__main__":
    main()

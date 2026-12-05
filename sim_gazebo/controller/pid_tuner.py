#!/usr/bin/env python3
"""Gazebo bridge for our drone: odometry (200 Hz) -> fc.Controller -> rotor speeds; wind; HTTP API.

Ported from CAO 14.0 (Matrice 400). The flight logic itself is in sim_gazebo/fc (pure Python, unit-tested,
also flies the 6-DOF fallback). This file only does the Gazebo I/O:
  /model/greenathon_quad/odometry  -> pose; velocities from consecutive poses (no twist-frame ambiguity)
  /greenathon_quad/command/motor_speed  <- rotor speeds
  /world/beach_survey/wind  <- fc.Wind (mean + gust + turbulence), 20 Hz
HTTP API on 127.0.0.1:8765 (tuner_window.py, wind_viz.py, tools/): GET /api/state?since=N;
POST /api/{gains,setpoint,wind,arm,save,reset,mission}. /api/mission {"csv", "step_x", "log"} flies
take-off -> hold -> x-step -> survey CSV -> return -> land, then writes the log CSV.
No blocking gz service calls in the control loop (they hold the GIL and stall it).
"""
import csv
import json
import math
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from gz.msgs10.actuators_pb2 import Actuators
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.wind_pb2 import Wind as WindMsg
from gz.transport13 import Node

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..")
sys.path.insert(0, SIM)
from fc import mission as M  # noqa: E402
from fc.control import DEFAULT_GAINS, Controller  # noqa: E402
from fc.flight import FlightPlan  # noqa: E402
from fc.sixdof import LOG_FIELDS  # noqa: E402
from fc.vehicle import Vehicle  # noqa: E402
from fc.wind import Wind  # noqa: E402

GAINS_FILE = os.path.join(HERE, "gains.json")
MODEL_SDF = os.path.join(SIM, "models", "greenathon_quad", "model.sdf")
DEFAULT_MISSION = os.path.join(SIM, "missions", "survey.csv")
DEFAULT_LOG = os.path.join(SIM, "..", "results", "gazebo_mission_log.csv")
WORLD, MODEL, PORT = "beach_survey", "greenathon_quad", 8765
SPAWN_Z = 0.01   # same as the <include> pose in worlds/beach_survey.sdf


def clip(v, lo, hi):
    return max(lo, min(hi, v))


class Bridge:
    def __init__(self):
        self.lock = threading.Lock()
        self.veh = Vehicle.load()
        gains = json.loads(json.dumps(DEFAULT_GAINS))
        if os.path.exists(GAINS_FILE):
            with open(GAINS_FILE) as f:
                for loop, g in json.load(f).items():
                    gains.setdefault(loop, {}).update(g)
        self.ctl = Controller(self.veh, gains)
        self.setpoint = {"x": 0.0, "y": 0.0, "z": 5.0, "yaw_deg": 0.0}
        self.wind_cfg = {"speed": 0.0, "dir_deg": 0.0, "gust": 0.0, "gust_period": 6.0, "turb": 0.0}
        self.wind = Wind(**self.wind_cfg)
        self.armed = False          # arm from the tuner window, POST /api/arm, or /api/mission
        self.wind_now = (0.0, 0.0)
        self.sim_t = 0.0
        self.log = deque(maxlen=4000)   # 50 Hz samples for the UI
        self.seq = 0
        self.prev = None
        self.tick = 0
        self.mission = None         # {"plan", "t0", "rows", "log", "phase", "done"}

        self.node = Node()
        self.motor_pub = self.node.advertise(f"/{MODEL}/command/motor_speed", Actuators)
        self.wind_pub = self.node.advertise(f"/world/{WORLD}/wind", WindMsg)
        self.node.subscribe(Odometry, f"/model/{MODEL}/odometry", self.on_odom)
        threading.Thread(target=self.wind_loop, daemon=True).start()

    # ---------------- control loop (gz-transport callback thread) ----------------
    def on_odom(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        p, q = msg.pose.position, msg.pose.orientation
        qw, qx, qy, qz = q.w, q.x, q.y, q.z
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        pitch = math.asin(clip(2 * (qw * qy - qz * qx), -1, 1))
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        pos = np.array([p.x, p.y, p.z])

        with self.lock:
            sp = dict(self.setpoint)
            armed, mission = self.armed, self.mission
            prev, self.prev = self.prev, (t, pos, (qw, qx, qy, qz))
            if prev is None or not (0 < t - prev[0] < 0.1):   # first msg or sim reset
                self.ctl.reset()
                return
            self.sim_t = t
            dt = t - prev[0]
            vel = (pos - prev[1]) / dt
            # body rates from dq = conj(q_prev) * q
            w0, x0, y0, z0 = prev[2]
            dw = w0 * qw + x0 * qx + y0 * qy + z0 * qz
            dx = w0 * qx - x0 * qw - y0 * qz + z0 * qy
            dy = w0 * qy + x0 * qz - y0 * qw - z0 * qx
            dz = w0 * qz - x0 * qy + y0 * qx - z0 * qw
            s = 2.0 / dt if dw >= 0 else -2.0 / dt
            rates = np.array([dx * s, dy * s, dz * s])

            phase = "manual"
            if mission is not None and not mission["done"]:
                if mission["t0"] is None:
                    mission["t0"] = t
                ref = mission["plan"].reference(t - mission["t0"])
                phase = mission["phase"] = ref.phase
                rp, rv, ra, ryaw = ref.pos, ref.vel, ref.acc, ref.yaw
                if ref.done:
                    self.finish_mission()
                    armed = False
            else:
                rp = np.array([sp["x"], sp["y"], sp["z"]])
                rv = ra = np.zeros(3)
                ryaw = math.radians(sp["yaw_deg"])

            w = np.zeros(4)
            info = {"roll_d": 0.0, "pitch_d": 0.0}
            if armed:
                w, info = self.ctl.update(pos, vel, (roll, pitch, yaw), rates, rp, rv, ra, ryaw, dt)
            else:
                self.ctl.reset()

        out = Actuators()
        out.velocity.extend(w.tolist())
        self.motor_pub.publish(out)

        self.tick += 1
        if self.tick % 4 == 0:   # 50 Hz
            wx, wy = self.wind_now
            with self.lock:
                self.seq += 1
                self.log.append({
                    "seq": self.seq, "t": round(t, 3), "phase": phase,
                    "x": p.x, "y": p.y, "z": p.z, "sx": rp[0], "sy": rp[1], "sz": rp[2],
                    "roll": math.degrees(roll), "pitch": math.degrees(pitch), "yaw": math.degrees(yaw),
                    "roll_d": math.degrees(info["roll_d"]), "pitch_d": math.degrees(info["pitch_d"]),
                    "yaw_d": math.degrees(ryaw), "wx": wx, "wy": wy, "w": [round(v) for v in w],
                })
                m = self.mission
                if m is not None and not m["done"] and phase != "manual":
                    m["rows"].append({
                        "t": round(t - m["t0"], 3), "phase": phase, "x": p.x, "y": p.y, "z": p.z,
                        "vx": vel[0], "vy": vel[1], "vz": vel[2],
                        "roll": math.degrees(roll), "pitch": math.degrees(pitch), "yaw": math.degrees(yaw),
                        "rx": rp[0], "ry": rp[1], "rz": rp[2], "rvx": rv[0], "rvy": rv[1], "rvz": rv[2],
                        "ryaw": math.degrees(ryaw), "w0": w[0], "w1": w[1], "w2": w[2], "w3": w[3],
                        "wind_x": wx, "wind_y": wy})

    def finish_mission(self):
        """Called with the lock held: disarm and write the log (small file, fine in this thread)."""
        m = self.mission
        m["done"], m["phase"] = True, "done"
        self.armed = False
        os.makedirs(os.path.dirname(os.path.abspath(m["log"])), exist_ok=True)
        with open(m["log"], "w", newline="") as f:
            wr = csv.DictWriter(f, LOG_FIELDS, lineterminator="\n")
            wr.writeheader()
            for r in m["rows"]:
                wr.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"mission done: {len(m['rows'])} samples -> {m['log']}", flush=True)

    # ---------------- wind generator ----------------
    def wind_loop(self):
        while True:
            with self.lock:
                wind = self.wind
            wx, wy = wind.at(self.sim_t)   # follows sim time, so gusts stay right at any real-time factor
            msg = WindMsg()
            msg.linear_velocity.x, msg.linear_velocity.y = wx, wy
            msg.enable_wind = True
            self.wind_pub.publish(msg)
            self.wind_now = (wx, wy)
            time.sleep(0.05)

    # ---------------- commands ----------------
    def update(self, kind, data):
        with self.lock:
            if kind == "gains":
                self.ctl.set_gains({loop: {k: float(v) for k, v in g.items()} for loop, g in data.items()})
            elif kind == "setpoint":
                self.setpoint.update({k: float(v) for k, v in data.items()})
            elif kind == "wind":
                self.wind_cfg.update({k: float(v) for k, v in data.items()})
                self.wind = Wind(**self.wind_cfg)
            elif kind == "arm":
                self.armed = bool(data.get("armed"))
                self.mission = None
                self.ctl.reset()
            elif kind == "save":
                with open(GAINS_FILE, "w") as f:
                    json.dump(self.ctl.gains, f, indent=2)
            elif kind == "reset":
                self.log.clear()
                self.mission = None
            elif kind == "mission":
                return self.start_mission(data)
        if kind == "reset":
            return {"ok": self.respawn()}
        return {"ok": True}

    def start_mission(self, data):
        """Lock held. Home = where the drone is now (on the ground)."""
        try:
            wps = M.validate(M.read_csv(data.get("csv") or DEFAULT_MISSION))
        except (OSError, ValueError) as e:
            return {"ok": False, "error": str(e)}
        home = self.prev[1] if self.prev is not None else np.array([0.0, 0.0, SPAWN_Z])
        plan = FlightPlan((home[0], home[1], home[2]), wps, step_x=float(data.get("step_x", 2.0)))
        self.mission = {"plan": plan, "t0": None, "rows": [], "phase": "start", "done": False,
                        "log": data.get("log") or DEFAULT_LOG, "duration": plan.duration}
        self.ctl.reset()
        self.armed = True
        return {"ok": True, "duration": plan.duration, "waypoints": len(wps)}

    def respawn(self):
        """Put the drone back on the ground by removing and re-spawning the model (not a world reset:
        gz-sim 8 corrupts its heap when a WorldControl reset reloads the motor-model systems with the GUI open)."""
        ent = Entity()
        ent.name, ent.type = MODEL, Entity.MODEL
        fac = EntityFactory()
        with open(MODEL_SDF) as f:
            fac.sdf = f.read()
        fac.name = MODEL
        fac.pose.position.z = SPAWN_Z
        for attempt in range(30):
            if attempt % 5 == 0:
                self.node.request(f"/world/{WORLD}/remove", ent, Entity, Boolean, 3000)
            ok, rep = self.node.request(f"/world/{WORLD}/create", fac, EntityFactory, Boolean, 3000)
            if ok and rep.data:
                with self.lock:
                    self.prev = None
                    self.log.clear()
                return True
            time.sleep(0.1)
        return False

    def snapshot(self, since):
        with self.lock:
            m = self.mission
            mission = None if m is None else {"phase": m["phase"], "done": m["done"], "log": m["log"],
                                              "duration": m["duration"], "samples": len(m["rows"])}
            return {"seq": self.seq, "gains": self.ctl.gains, "setpoint": self.setpoint, "wind": self.wind_cfg,
                    "armed": self.armed, "sim_t": self.sim_t, "mission": mission,
                    "samples": [s for s in self.log if s["seq"] > since][-1500:]}


CTRL = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/state":
            since = int(parse_qs(u.query).get("since", ["0"])[0])
            return self.send(200, CTRL.snapshot(since))
        self.send(404, {"error": "not found"})

    def do_POST(self):
        kind = urlparse(self.path).path.rsplit("/", 1)[-1]
        if kind not in ("gains", "setpoint", "wind", "arm", "save", "reset", "mission"):
            return self.send(404, {"error": "unknown command"})
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n) or b"{}")
        self.send(200, CTRL.update(kind, data))


def main():
    global CTRL
    CTRL = Bridge()
    print(f"controller running (API on port {PORT})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

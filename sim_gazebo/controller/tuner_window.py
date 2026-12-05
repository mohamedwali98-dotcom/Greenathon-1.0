#!/usr/bin/env python3
"""Desktop PID tuner window (ported from CAO 14.0; adds the "Fly survey" button) (Tk + matplotlib), runs in WSL next to the Gazebo window.

Sliders/boxes for the gains (applied live), setpoint + step buttons, wind, Arm / Reset / Save,
and live plots. Talks to controller/pid_tuner.py (started by run.sh) on 127.0.0.1:8765.
"""
import json
import tkinter as tk
import urllib.request
import warnings
from tkinter import ttk

# harmless: system + pip matplotlib both installed; only 3D plots (unused here) are affected
warnings.filterwarnings("ignore", message="Unable to import Axes3D")
import matplotlib  # noqa: E402
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

API = "http://127.0.0.1:8765/api"
LOOPS = [("altitude", "Altitude  (z)", {"kp": 15, "ki": 5, "kd": 10}),
         ("position", "Position  (x, y)", {"kp": 10, "ki": 2, "kd": 10}),
         ("attitude", "Attitude  (roll, pitch)", {"kp": 150, "ki": 30, "kd": 40}),
         ("yaw", "Yaw", {"kp": 30, "ki": 5, "kd": 15})]
WIND = [("speed", "speed [m/s]", 0, 20), ("dir_deg", "towards [deg]", 0, 360), ("gust", "gust [m/s]", 0, 10),
        ("gust_period", "gust period [s]", 1, 20), ("turb", "turbulence σ", 0, 3)]
PLOTS = [("Altitude [m]", [("z", "z"), ("sz", "setpoint")]),
         ("Horizontal position [m]", [("x", "x"), ("sx", "x sp"), ("y", "y"), ("sy", "y sp")]),
         ("Roll / pitch [deg]", [("roll", "roll"), ("roll_d", "roll cmd"), ("pitch", "pitch"), ("pitch_d", "pitch cmd")]),
         ("Yaw [deg]", [("yaw", "yaw"), ("yaw_d", "setpoint")]),
         ("Rotor speed [rad/s]", [("w0", "rotor 0"), ("w1", "rotor 1"), ("w2", "rotor 2"), ("w3", "rotor 3")]),
         ("Wind [m/s]", [("wx", "wind x"), ("wy", "wind y")])]
WINDOW_S = 20.0


def api(kind, body=None):
    if body is None:
        return json.load(urllib.request.urlopen(f"{API}/{kind}", timeout=2))
    req = urllib.request.Request(f"{API}/{kind}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))   # reset respawns the drone: can be slow


class Tuner:
    def __init__(self, root):
        self.root, self.data, self.last_seq, self.pending, self.armed = root, [], 0, {}, True
        root.title("Greenathon quad PID Tuner")
        root.geometry("1400x860")
        ttk.Style().theme_use("clam")
        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="y")
        right = ttk.Frame(root)
        right.pack(side="right", fill="both", expand=True)

        top = ttk.Frame(left)
        top.pack(fill="x", pady=(0, 6))
        self.status = ttk.Label(left, text="connecting...")
        self.status.pack(anchor="w", pady=(0, 6))
        self.arm_btn = ttk.Button(top, text="Disarm", command=self.toggle_arm)
        self.arm_btn.pack(side="left", padx=2)
        ttk.Button(top, text="Reset sim", command=self.reset).pack(side="left", padx=2)
        ttk.Button(top, text="Fly survey", command=lambda: self.send("mission", {})).pack(side="left", padx=2)
        self.save_btn = ttk.Button(top, text="Save gains", command=self.save)
        self.save_btn.pack(side="left", padx=2)

        self.setters = {}
        gains = ttk.LabelFrame(left, text="PID gains (applied live)", padding=6)
        gains.pack(fill="x")
        for key, title, maxes in LOOPS:
            ttk.Label(gains, text=title, font=("TkDefaultFont", 10, "bold")).pack(anchor="w", pady=(4, 0))
            for k in ("kp", "ki", "kd"):
                self.slider(gains, k.capitalize(), 0, maxes[k],
                            lambda v, key=key, k=k: self.send("gains", {key: {k: v}}), f"{key}.{k}")

        sp = ttk.LabelFrame(left, text="Setpoint", padding=6)
        sp.pack(fill="x", pady=6)
        self.sp = {}
        row = ttk.Frame(sp)
        row.pack(fill="x")
        for k, lbl in (("x", "x [m]"), ("y", "y [m]"), ("z", "z [m]"), ("yaw_deg", "yaw [deg]")):
            ttk.Label(row, text=lbl).pack(side="left")
            e = ttk.Entry(row, width=6)
            e.pack(side="left", padx=(2, 8))
            self.sp[k] = e
        row = ttk.Frame(sp)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Apply", command=self.apply_sp).pack(side="left", padx=2)
        for k, d, lbl in (("z", 1, "z +1"), ("z", -1, "z −1"), ("x", 2, "x +2"), ("x", -2, "x −2"), ("yaw_deg", 45, "yaw +45")):
            ttk.Button(row, text=lbl, width=7, command=lambda k=k, d=d: self.step_sp(k, d)).pack(side="left", padx=2)

        wind = ttk.LabelFrame(left, text="Wind (arrows in the Gazebo window)", padding=6)
        wind.pack(fill="x")
        for key, lbl, lo, hi in WIND:
            self.slider(wind, lbl, lo, hi, lambda v, key=key: self.send("wind", {key: v}), f"wind.{key}")

        self.fig = Figure(figsize=(9, 8), dpi=90)
        self.axes, self.lines = [], []
        for i, (title, series) in enumerate(PLOTS):
            ax = self.fig.add_subplot(3, 2, i + 1)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
            self.lines.append([ax.plot([], [], lw=1.4, ls="--" if k.startswith("s") or k.endswith("_d") else "-",
                                       label=lbl)[0] for k, lbl in series])
            ax.legend(fontsize=7, loc="upper left")
            self.axes.append(ax)
        self.fig.tight_layout()   # once: re-running the layout on every redraw costs a whole CPU core
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.init_from_server()
        self.poll()

    # ---- widgets ----
    def slider(self, parent, label, lo, hi, on_change, key):
        row = ttk.Frame(parent)
        row.pack(fill="x")
        ttk.Label(row, text=label, width=14).pack(side="left")
        var = tk.DoubleVar()
        txt = tk.StringVar()
        scale = ttk.Scale(row, from_=lo, to=hi, variable=var, length=230)
        scale.pack(side="left", padx=4)
        entry = ttk.Entry(row, textvariable=txt, width=8)
        entry.pack(side="left")

        def from_scale(_=None):
            v = round(var.get(), 4)
            txt.set(f"{v:g}")
            self.debounce(key, lambda: on_change(v))

        def from_entry(_=None):
            try:
                v = float(txt.get())
            except ValueError:
                return
            var.set(v)
            on_change(v)

        scale.configure(command=from_scale)
        entry.bind("<Return>", from_entry)
        entry.bind("<FocusOut>", from_entry)
        self.setters[key] = lambda v: (var.set(v), txt.set(f"{v:g}"))

    def debounce(self, key, fn, ms=120):
        if key in self.pending:
            self.root.after_cancel(self.pending[key])
        self.pending[key] = self.root.after(ms, fn)

    # ---- commands ----
    def send(self, kind, body):
        try:
            api(kind, body)
        except OSError as e:
            self.status.configure(text=f"controller offline ({e.__class__.__name__})")

    def init_from_server(self):
        try:
            s = api("state?since=999999999")
        except OSError:
            self.status.configure(text="waiting for the controller...")
            self.root.after(1000, self.init_from_server)
            return
        for key, _, _ in LOOPS:
            for k in ("kp", "ki", "kd"):
                self.setters[f"{key}.{k}"](s["gains"][key][k])
        for key, *_ in WIND:
            self.setters[f"wind.{key}"](s["wind"][key])
        for k, e in self.sp.items():
            e.delete(0, "end")
            e.insert(0, f"{s['setpoint'][k]:g}")
        self.armed = s["armed"]
        self.arm_btn.configure(text="Disarm" if self.armed else "Arm")

    def apply_sp(self):
        try:
            self.send("setpoint", {k: float(e.get()) for k, e in self.sp.items()})
        except ValueError:
            self.status.configure(text="setpoint: numbers only")

    def step_sp(self, k, d):
        e = self.sp[k]
        v = float(e.get() or 0) + d
        e.delete(0, "end")
        e.insert(0, f"{v:g}")
        self.apply_sp()

    def toggle_arm(self):
        self.armed = not self.armed
        self.send("arm", {"armed": self.armed})
        self.arm_btn.configure(text="Disarm" if self.armed else "Arm")

    def reset(self):
        self.status.configure(text="respawning the drone...")
        self.root.update_idletasks()
        self.send("reset", {})
        self.data, self.last_seq = [], 0

    def save(self):
        self.send("save", {})
        self.save_btn.configure(text="Saved ✓")
        self.root.after(1500, lambda: self.save_btn.configure(text="Save gains"))

    # ---- live plots ----
    def poll(self):
        try:
            s = api(f"state?since={self.last_seq}")
            if s["seq"] < self.last_seq:   # controller restarted: its sample counter started again
                self.data, self.last_seq = [], 0
            for r in s["samples"]:
                if self.data and r["t"] < self.data[-1]["t"]:
                    self.data = []
                r["w0"], r["w1"], r["w2"], r["w3"] = r["w"]
                self.data.append(r)
                self.last_seq = r["seq"]
            self.data = self.data[-2000:]
            self.draw()
        except OSError:
            self.status.configure(text="controller offline - is run.ps1 running?")
        self.root.after(500, self.poll)   # 2 Hz: keep CPU for the sim + controller

    def draw(self):
        if not self.data:
            return
        last = self.data[-1]
        rows = [r for r in self.data if r["t"] >= last["t"] - WINDOW_S]
        rows = rows[::max(1, len(rows) // 250)]   # ~250 points per line is plenty on screen
        t = [r["t"] for r in rows]
        for ax, lines, (_, series) in zip(self.axes, self.lines, PLOTS):
            for line, (k, _) in zip(lines, series):
                line.set_data(t, [r[k] for r in rows])
            ax.relim()
            ax.autoscale_view()
            ax.set_xlim(last["t"] - WINDOW_S, last["t"])
        self.canvas.draw_idle()
        err = ((last["x"] - last["sx"]) ** 2 + (last["y"] - last["sy"]) ** 2) ** 0.5
        wind = (last["wx"] ** 2 + last["wy"] ** 2) ** 0.5
        self.status.configure(text=f"{last.get('phase', 'manual')}   t = {last['t']:.1f} s   z err {last['z'] - last['sz']:+.2f} m   "
                                   f"xy err {err:.2f} m   wind {wind:.1f} m/s")


if __name__ == "__main__":
    root = tk.Tk()
    Tuner(root)
    root.mainloop()

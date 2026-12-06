#!/usr/bin/env python3
"""Report screenshots of the Gazebo and PID tuner windows (run inside WSL while `bash run.sh` shows the GUI):

    python3 tools/gui_screenshots.py
Sets 4 m/s gusty wind across the lanes, hovers at 5 m -> figures/gazebo_gui_hover.png, restarts the tuner window
(so its wind sliders show the wind) -> figures/gazebo_tuner_window.png, then flies the survey CSV and grabs the
Gazebo window 20 s and 60 s into the survey phase -> figures/gazebo_gui_survey.png, gazebo_gui_survey2.png.
"""
import json
import os
import subprocess
import time
import urllib.request

SIM = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FIG = os.path.join(SIM, "..", "figures")
API = "http://127.0.0.1:8765/api/"


def get(p):
    return json.load(urllib.request.urlopen(API + p, timeout=5))


def post(p, d):
    req = urllib.request.Request(API + p, json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=5))


def grab(title, name, size=None):
    cmd = ["python3", os.path.join(SIM, "tools", "grab_window.py"), title, os.path.join(FIG, name)]
    print(subprocess.run(cmd + (["--size", size] if size else []), capture_output=True, text=True).stdout.strip(),
          flush=True)


def main():
    for _ in range(90):
        try:
            get("state?since=999999999")
            break
        except OSError:
            time.sleep(1)
    time.sleep(5)
    post("wind", {"speed": 4, "dir_deg": 90, "gust": 1.6, "gust_period": 5, "turb": 0.6})
    post("setpoint", {"x": 0, "y": 0, "z": 5, "yaw_deg": 0})
    post("arm", {"armed": True})
    time.sleep(35)
    grab("Gazebo Sim", "gazebo_gui_hover.png", "1600x900")
    subprocess.run(["pkill", "-f", "controller/tuner_window.py"])
    subprocess.Popen(["setsid", "python3", "controller/tuner_window.py"], cwd=SIM, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    time.sleep(30)                       # tuner plots fill with live data
    grab("PID Tuner", "gazebo_tuner_window.png")
    post("mission", {"csv": os.path.join(SIM, "missions", "survey.csv"), "step_x": 2.0, "log": "/tmp/gui_mission_log.csv"})
    shots, t_survey = [(20.0, "gazebo_gui_survey.png"), (60.0, "gazebo_gui_survey2.png")], None
    while shots:
        s = get("state?since=999999999")
        m = s["mission"] or {}
        if m.get("phase") == "survey" and t_survey is None:
            t_survey = s["sim_t"]
        if t_survey is not None and s["sim_t"] - t_survey >= shots[0][0]:
            grab("Gazebo Sim", shots.pop(0)[1])
        time.sleep(0.5)


if __name__ == "__main__":
    main()

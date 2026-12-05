#!/usr/bin/env python3
"""Fly the survey CSV in the standalone 6-DOF sim (no Gazebo), same controller and log format.

    python sim_gazebo/tools/run_sixdof.py [--csv sim_gazebo/missions/survey.csv] [--wind 0]
        [--out results/gazebo_sixdof_log.csv]
Wind like run_mission.py: towards +y (across the lanes), gust 40 %, turbulence sigma 15 % of the mean.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..")
sys.path.insert(0, SIM)
from fc import mission as M  # noqa: E402
from fc.control import DEFAULT_GAINS, Controller  # noqa: E402
from fc.sixdof import LOG_FIELDS, fly  # noqa: E402
from fc.vehicle import Vehicle  # noqa: E402
from fc.wind import Wind  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(SIM, "missions", "survey.csv"))
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(SIM, "..", "results", "gazebo_sixdof_log.csv"))
    a = ap.parse_args()
    gains = json.loads(json.dumps(DEFAULT_GAINS))
    gfile = os.path.join(SIM, "controller", "gains.json")
    if os.path.exists(gfile):                       # same gains as the Gazebo controller
        with open(gfile) as f:
            for loop, g in json.load(f).items():
                gains.setdefault(loop, {}).update(g)
    veh = Vehicle.load()
    w = a.wind
    log = fly(veh, Controller(veh, gains), M.validate(M.read_csv(a.csv)),
              Wind(w, 90.0, 0.4 * w, 5.0, 0.15 * w, seed=a.seed))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, LOG_FIELDS, lineterminator="\n")
        wr.writeheader()
        for r in log:
            wr.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(log)} samples, {log[-1]['t']:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()

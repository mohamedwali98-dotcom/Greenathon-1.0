"""Phone power / energy / thermal logger over adb (P5).

Usage:
    python deploy/phone_power.py --seconds 60  --tag idle    # -> results/power_idle.csv
    python deploy/phone_power.py --seconds 600 --tag load    # run during the benchmark
    python deploy/phone_power.py --energy-fps 24.3 --meter-idle-w 2.9 --meter-load-w 7.8
        # -> results/energy_phone.csv: meter W and phone-reported W side by side

Every second it reads, in one `adb shell` call, /sys/class/power_supply/battery/{current_now,
voltage_now,temp} and every /sys/class/thermal/thermal_zone*/temp. Android reports current in uA
(some vendors mA), negative or positive depending on the vendor, and voltage in uV (or mV):
`power_from_raw` always returns positive watts.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BATT = "/sys/class/power_supply/battery"
# battery/current_now is root-only on Android 16 (Redmi Note 14 Pro+): no phone-side W, energy comes from the USB meter
SHELL_CMD = "dumpsys battery | grep -E '^  (voltage|temperature):'; echo ZONES; cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null"
FIELDS = ["t_s", "current_raw", "voltage_raw", "power_w", "batt_temp_c", "max_zone_c"]


def power_from_raw(current_raw: int, voltage_raw: int) -> float:
    """Watts, always >= 0. Scale comes from the voltage (uV if > 100000, else mV); the current
    uses the same scale (uA with uV, mA with mV), so a near-zero current is never mis-scaled."""
    micro = abs(voltage_raw) > 100_000
    scale = 1e-6 if micro else 1e-3
    return abs(current_raw) * scale * abs(voltage_raw) * scale


def energy_metrics(p_load_w: float, p_idle_w: float, fps: float) -> dict:
    return {
        "J_per_img": p_load_w / fps,
        "J_per_img_net": (p_load_w - p_idle_w) / fps,
        "fps_per_W": fps / p_load_w,
    }


def _zone_c(v: int) -> float | None:
    c = v / 1000 if abs(v) >= 1000 else float(v)  # most zones are milli-degC, a few plain degC
    return c if -40 < c < 150 else None  # drop sentinels such as -273000


def parse_sample(text: str) -> dict:
    batt, _, zone_text = text.partition("ZONES")
    kv = dict(re.findall(r"(voltage|temperature):\s*(-?\d+)", batt))
    zones = [int(x) for x in zone_text.split() if x.lstrip("-").isdigit()]
    temps = [c for v in zones if (c := _zone_c(v)) is not None]
    return {
        "current_raw": None,
        "voltage_raw": int(kv["voltage"]),
        "power_w": None,
        "batt_temp_c": int(kv["temperature"]) / 10,
        "max_zone_c": max(temps) if temps else None,
    }


def mean_power(csv_path: Path) -> float:
    with open(csv_path, newline="") as f:
        p = [float(r["power_w"]) for r in csv.DictReader(f)]
    return sum(p) / len(p)


def log(seconds: int, tag: str, interval: float = 1.0) -> Path:
    out = REPO / "results" / f"power_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i in range(int(seconds / interval)):
            time.sleep(max(0.0, t0 + i * interval - time.monotonic()))  # fixed 1 Hz grid, no drift
            text = subprocess.run(["adb", "shell", SHELL_CMD], capture_output=True, text=True, check=True).stdout
            row = {"t_s": round(time.monotonic() - t0, 2), **parse_sample(text)}
            w.writerow(row)
            f.flush()
            print(row)
    return out


def write_energy(fps: float, meter_idle_w: float | None, meter_load_w: float | None) -> Path:
    """Phone-reported W (from power_idle/power_load.csv) next to the USB meter's W."""
    res = REPO / "results"
    res.mkdir(parents=True, exist_ok=True)
    rows = []  # no phone_battery row: this phone does not expose battery current (see SHELL_CMD)
    if meter_idle_w is not None and meter_load_w is not None:
        rows.append({"source": "usb_meter", "idle_w": meter_idle_w, "load_w": meter_load_w, "fps": fps,
                     **energy_metrics(meter_load_w, meter_idle_w, fps)})
    if not rows:
        raise SystemExit("pass --meter-idle-w and --meter-load-w (USB meter readings)")
    out = res / "energy_phone.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--tag", default="idle", help="writes results/power_<tag>.csv")
    ap.add_argument("--energy-fps", type=float, help="instead of logging: write results/energy_phone.csv")
    ap.add_argument("--meter-idle-w", type=float)
    ap.add_argument("--meter-load-w", type=float)
    a = ap.parse_args()
    if a.energy_fps:
        print(write_energy(a.energy_fps, a.meter_idle_w, a.meter_load_w))
    else:
        print(log(a.seconds, a.tag))


if __name__ == "__main__":
    main()

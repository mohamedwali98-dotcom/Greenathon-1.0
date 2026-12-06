import csv

import pytest

from phone_power import energy_metrics, mean_power, parse_sample, power_from_raw


def test_power_units_and_sign():
    assert power_from_raw(-500000, 4000000) == pytest.approx(2.0)  # uA, uV, discharging (negative)
    assert power_from_raw(500000, 4000000) == pytest.approx(2.0)
    assert power_from_raw(500, 4000) == pytest.approx(2.0)  # mA, mV
    assert power_from_raw(-500, 4000) == pytest.approx(2.0)


def test_power_small_current_keeps_micro_scale():
    # Near-zero current at 100 % charge must not be mistaken for mA (scale follows the voltage).
    assert power_from_raw(5000, 4000000) == pytest.approx(0.02)


def test_energy_metrics():
    e = energy_metrics(8.0, 3.0, 10.0)
    assert e["J_per_img"] == pytest.approx(0.8)
    assert e["J_per_img_net"] == pytest.approx(0.5)
    assert e["fps_per_W"] == pytest.approx(1.25)


def test_parse_sample():
    # adb output of SHELL_CMD: `dumpsys battery` voltage (mV) / temperature (0.1 degC), then every
    # thermal_zone*/temp. battery/current_now is root-only on Android 16 (Redmi Note 14 Pro+): no phone W.
    s = parse_sample("  voltage: 4066\n  temperature: 348\nZONES\n41000\n-273000\n55500\n38\n")
    assert s["voltage_raw"] == 4066 and s["current_raw"] is None and s["power_w"] is None
    assert s["batt_temp_c"] == pytest.approx(34.8)
    assert s["max_zone_c"] == pytest.approx(55.5)  # milli-degC normalised, -273 sentinel ignored


def test_energy_from_meter_only(tmp_path, monkeypatch):
    import phone_power
    monkeypatch.setattr(phone_power, "REPO", tmp_path)
    out = phone_power.write_energy(12.0, 3.0, 6.0)
    rows = list(csv.DictReader(open(out)))
    assert [r["source"] for r in rows] == ["usb_meter"]
    assert float(rows[0]["J_per_img"]) == pytest.approx(0.5)


def test_mean_power(tmp_path):
    f = tmp_path / "power_load.csv"
    f.write_text("t_s,current_raw,voltage_raw,power_w,batt_temp_c,max_zone_c\n0,1,1,2.0,30,40\n1,1,1,4.0,30,41\n")
    assert mean_power(f) == pytest.approx(3.0)

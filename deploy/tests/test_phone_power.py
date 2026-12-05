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
    # adb output of: battery current_now, voltage_now, temp, then every thermal_zone*/temp
    s = parse_sample("-812345\n4321000\n312\n41000\n-273000\n55500\n38\n")
    assert s["current_raw"] == -812345 and s["voltage_raw"] == 4321000
    assert s["batt_temp_c"] == pytest.approx(31.2)
    assert s["max_zone_c"] == pytest.approx(55.5)  # milli-degC normalised, -273 sentinel ignored
    assert s["power_w"] == pytest.approx(0.812345 * 4.321)


def test_mean_power(tmp_path):
    f = tmp_path / "power_load.csv"
    f.write_text("t_s,current_raw,voltage_raw,power_w,batt_temp_c,max_zone_c\n0,1,1,2.0,30,40\n1,1,1,4.0,30,41\n")
    assert mean_power(f) == pytest.approx(3.0)

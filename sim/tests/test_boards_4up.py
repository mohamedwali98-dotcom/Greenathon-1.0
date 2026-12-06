from boards_4up import score


def test_gpu_scale():
    assert score("gpu", 90, 14) == (1, 6, 4)       # >=30 FPS, p95 < 40 ms
    assert score("gpu", 20, 60) == (2, 4, 2)
    assert score("gpu", 4, 250) == (4, 1, 1)


def test_sbc_scale():
    assert score("sbc", 7.4, 160) == (2, 4, 2)     # 5-10 FPS, p95 150-500 ms
    assert score("sbc", 10, 149) == (1, 6, 4)


def test_mcu_scale():
    assert score("mcu", 0.16, 6500) == (4, 1, 1)   # < 0.5 FPS, p95 > 1000 ms
    assert score("mcu", 1.2, 900) == (3, 2, 2)

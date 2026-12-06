from phone_pareto import points

QUANT = [{"model": "tflite_fp16", "mask_map50_95": "0.55", "pred_json": "r/quant_val/best_fp16_val/predictions.json"},
         {"model": "tflite_int8", "mask_map50_95": "0.50", "pred_json": "r/quant_val/best_int8_dynamic_val/predictions.json"}]


def test_points_join_accuracy_latency_energy_per_file():
    bench = [{"model": "best_fp16.tflite", "delegate": "gpu", "p50_ms": "", "mean_ms": "20", "fps": "50"},
             {"model": "best_int8_dynamic.tflite", "delegate": "cpu", "p50_ms": "80", "mean_ms": "85", "fps": "12"}]
    energy = [{"source": "usb_meter", "load_w": "6.0", "idle_w": "2.0"}]
    p = points(QUANT, bench, energy)
    assert [(x["variant"], x["acc"], x["p50_ms"]) for x in p] == [("fp16_gpu", 55.0, 20.0), ("int8_dynamic_cpu", 50.0, 80.0)]
    assert abs(p[0]["J_per_img"] - 6.0 / 50) < 1e-9


def test_file_without_measured_accuracy_is_skipped():
    bench = [{"model": "best_int8.tflite", "delegate": "cpu", "p50_ms": "40", "mean_ms": "41", "fps": "24"}]
    assert points(QUANT, bench, [{"source": "usb_meter", "load_w": "6.0"}]) == []

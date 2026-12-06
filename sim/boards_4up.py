"""4-board split-screen simulation (P5): the final model on ESP32-S3, Raspberry Pi 5, Jetson and a phone.
Each quadrant shows only the drone camera's view of the Rejiche Beach Blender scene, with the model's masks.

    D:/blender/blender.exe -b Cad/blender_rejiche_beach/rejiche_beach_sim.blend -P sim/blender_camera_frames.py -- 20
    python sim/boards_4up.py            # -> sim/boards_4up/index.html  +  figures/p5_boards_4up.png

Board figures come from sim/boards.json. They are ESTIMATES until replaced by the jury-slot
measurements (set "measured": true). Points follow the challenge's per-category scale (section 7).
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BOARDS = ROOT / "sim" / "boards.json"
OUT = ROOT / "sim" / "boards_4up"
CAM = OUT / "cam"
WEIGHTS = ROOT / "deploy/models/R4_final/best.pt"
FIG = ROOT / "figures/p5_boards_4up.png"
CONF, FRAME_PX = 0.25, 480

# category -> (FPS lower bounds for levels 1..3, p95 upper bounds for 4 and 2 pts)
SCALE = {"gpu": ((30, 15, 5), (40, 100)), "sbc": ((10, 5, 2), (150, 500)), "mcu": ((5, 2, 0.5), (300, 1000))}
CATEGORY = {"gpu": "Embedded GPU", "sbc": "SBC / smartphone", "mcu": "Microcontroller"}
FPS_PTS = {1: 6, 2: 4, 3: 2, 4: 1}


def score(category: str, fps: float, p95_ms: float) -> tuple[int, int, int]:
    """(FPS level, FPS points /6, p95 latency points /4) on the jury's per-category scale."""
    fps_bounds, lat_bounds = SCALE[category]
    level = next((i + 1 for i, b in enumerate(fps_bounds) if fps >= b), 4)
    lat_pts = 4 if p95_ms < lat_bounds[0] else 2 if p95_ms <= lat_bounds[1] else 1
    return level, FPS_PTS[level], lat_pts


def enrich(b: dict) -> dict:
    level, fps_pts, lat_pts = score(b["category"], b["fps"], b["p95_ms"])
    return {**b, "level": level, "fps_pts": fps_pts, "lat_pts": lat_pts, "category_name": CATEGORY[b["category"]],
            "j_per_img": b["power_w"] / b["fps"], "fps_per_w": b["fps"] / b["power_w"]}


def render_frames() -> list[str]:
    """Run the final model on the Blender drone-camera frames (sim/blender_camera_frames.py) and save the
    mask overlays; return relative frame paths."""
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    paths = []
    for k, src in enumerate(sorted(CAM.glob("cam_*.png"))):
        r = model.predict(str(src), imgsz=640, conf=CONF, device="cpu", verbose=False)[0]
        rel = f"frames/f{k:02d}.jpg"
        cv2.imwrite(str(OUT / rel), cv2.resize(r.plot(line_width=1, font_size=10), (FRAME_PX, FRAME_PX)),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(rel)
    assert paths, f"no camera frames in {CAM}: run sim/blender_camera_frames.py first"
    return paths


def write_html(boards: list[dict], frames: list[str], note: str) -> None:
    tpl = (ROOT / "sim" / "boards_4up_template.html").read_text(encoding="utf-8")
    # frames inlined as data URIs: the page is one self-contained file (works offline, copied anywhere)
    uris = ["data:image/jpeg;base64," + base64.b64encode((OUT / f).read_bytes()).decode() for f in frames]
    data = json.dumps({"boards": boards, "frames": uris, "note": note})
    (OUT / "index.html").write_text(tpl.replace("/*DATA*/null", data), encoding="utf-8")


def write_png(boards: list[dict], frames: list[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4))
    for ax, b, fr in zip(axes.flat, boards, frames):
        ax.imshow(cv2.cvtColor(cv2.imread(str(OUT / fr)), cv2.COLOR_BGR2RGB), extent=(0, 1, 0, 1))
        ax.set_xlim(0, 2.15)
        ax.set_ylim(0, 1)
        ax.axis("off")
        tag = "MEASURED" if b["measured"] else "ESTIMATED"
        ax.set_title(f'{b["name"]} | {b["category_name"]} | {b["runtime"]}  [{tag}]', fontsize=10, loc="left")
        rows = [("FPS", f'{b["fps"]:g}  (level {b["level"]}: {b["fps_pts"]}/6)'),
                ("Latency p50 / p95", f'{b["p50_ms"]:g} / {b["p95_ms"]:g} ms  ({b["lat_pts"]}/4)'),
                ("RAM", f'{b["ram_mb"]:g} MB  {b["ram_note"]}'),
                ("Model size", f'{b["model_mb"]:g} MB'),
                ("Power", f'{b["power_w"]:g} W'),
                ("Energy / image", f'{b["j_per_img"]:.3g} J'),
                ("FPS / W", f'{b["fps_per_w"]:.3g}'),
                ("Temperature", f'{b["temp_c"]} C, throttling: {"yes" if b["throttle"] else "no"}'),
                ("Quant. mAP loss", f'{b["quant"]}: -{b["map_loss_pts"]:g} pts'),
                ("Complexity", "9.9 GFLOPs, 4.93 GMACs, 2.86 M params")]
        for i, (k, v) in enumerate(rows):
            y = 0.95 - i * 0.085
            ax.text(1.05, y, k, fontsize=8.5, color="#555", va="top")
            ax.text(1.42, y, v, fontsize=8.5, color="#111", va="top", weight="bold" if i < 2 else None)
        ax.text(1.05, 0.06, b["footnote"], fontsize=7.5, color="#777", style="italic", va="bottom", wrap=True)
    fig.suptitle("P5: final model (YOLO11n-seg, 640x640) on four boards, drone camera over the Blender Rejiche Beach scene.\n"
                 "Board figures are ESTIMATES scaled from public "
                 "benchmarks, to be replaced by the jury-slot measurements", fontsize=11)
    fig.tight_layout()
    FIG.parent.mkdir(exist_ok=True)
    fig.savefig(FIG, dpi=130)


def main() -> None:
    cfg = json.loads(BOARDS.read_text(encoding="utf-8"))
    boards = [enrich(b) for b in cfg["boards"]]
    frames = render_frames()
    write_html(boards, frames, cfg["_note"])
    write_png(boards, frames)
    for b in boards:
        print(f'{b["id"]:8s} level {b["level"]} FPS {b["fps_pts"]}/6  p95 {b["lat_pts"]}/4  '
              f'{b["j_per_img"]:.3g} J/img  {b["fps_per_w"]:.3g} FPS/W')
    print("->", OUT / "index.html", "and", FIG)


if __name__ == "__main__":
    main()

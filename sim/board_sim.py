"""Board simulator: the real model runs on test images, each screen corner replays it at one board's speed.

    python sim/board_sim.py --weights deploy/models/rayen_f1/best.pt [--seconds 30] [--live]

Writes sim/out/board_demo.mp4 (2x2 split screen: Jetson, phone, Pi 5, ESP32-S3), a still
figures/boards_demo_frame.png and figures/boards_comparison.png. Every corner watches the same
drone feed; a board grabs the newest feed frame each time it starts an inference, so slow boards
lag and skip frames exactly like the real board would. Board speeds come from sim/boards.yaml
(estimated or measured, shown on each card).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
# Jury FPS grid (spec P5): level 1..3 lower bounds per category; below the last one = level 4.
FPS_GRID = {"embedded_gpu": (30, 15, 5), "sbc_phone": (10, 5, 2), "microcontroller": (5, 2, 0.5)}
CATEGORY_LABEL = {"embedded_gpu": "Embedded GPU", "sbc_phone": "Single-board / smartphone",
                  "microcontroller": "Microcontroller"}


@dataclass
class Board:
    name: str
    category: str
    chip: str
    runtime: str
    memory: str
    fps: float
    watts: float
    masks: bool
    status: str
    source: str


def load_boards(path: Path = HERE / "boards.yaml") -> list[Board]:
    return [Board(**b) for b in yaml.safe_load(Path(path).read_text(encoding="utf-8"))["boards"]]


def fps_level(category: str, fps: float) -> int:
    for level, lower in enumerate(FPS_GRID[category], start=1):
        if fps >= lower:
            return level
    return 4


def joules_per_image(watts: float, fps: float) -> float:
    return watts / fps


def frame_at(t: float, fps: float, feed_fps: float, n_frames: int) -> int:
    """Feed frame the board is showing at time t: the one it grabbed when it started its current inference."""
    started = math.floor(t * fps + 1e-9) / fps
    return min(math.floor(started * feed_fps + 1e-9), n_frames - 1)


# ---------------------------------------------------------------- rendering (needs ultralytics + cv2)

def predict_frames(weights: str, images: list[Path]):
    """Run the model once per image; keep a mask overlay and a box-only overlay (for detection-only boards)."""
    from ultralytics import YOLO
    model = YOLO(weights)
    seg, box = [], []
    for r in model.predict([str(p) for p in images], imgsz=640, conf=0.25, verbose=False, stream=True):
        seg.append(r.plot(boxes=False, masks=True, labels=False))
        box.append(r.plot(boxes=True, masks=False, labels=False, conf=False))
    return seg, box


def draw_card(img, b: Board, t: float, frame_idx: int, feed_idx: int):
    import cv2
    h, w = img.shape[:2]
    lines = [b.name, f"{CATEGORY_LABEL[b.category]} | {b.runtime}", b.chip, f"Memory {b.memory}",
             f"{b.fps:g} FPS  (jury level {fps_level(b.category, b.fps)})  latency {1000 / b.fps:.0f} ms",
             f"{b.watts:g} W  {joules_per_image(b.watts, b.fps):.2f} J/image  {b.fps / b.watts:.2f} FPS/W",
             f"[{b.status}]" + ("" if b.masks else "  boxes only: no segmentation on this chip"),
             f"lag {max(0, feed_idx - frame_idx)} frame(s) behind the drone"]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 22 + 19 * len(lines)), (20, 20, 20), -1)
    img[:] = cv2.addWeighted(overlay, 0.7, img, 0.3, 0)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62 if i == 0 else 0.47,
                    (80, 220, 255) if i == 0 else (240, 240, 240), 2 if i == 0 else 1, cv2.LINE_AA)
    return img


def compose(t, boards, seg, box, feed_fps):
    import numpy as np
    n = len(seg)
    feed_idx = min(math.floor(t * feed_fps), n - 1)
    tiles = []
    for b in boards:
        k = frame_at(t, b.fps, feed_fps, n)
        tiles.append(draw_card((seg if b.masks else box)[k].copy(), b, t, k, feed_idx))
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])


def comparison_figure(boards, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [b.name.replace(" (our board)", "\n(our board)") for b in boards]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    bars = ax[0].bar(names, [b.fps for b in boards], color=["#2a9d8f" if b.status == "measured" else "#8ab6d6"
                                                             for b in boards])
    ax[0].set_yscale("log"); ax[0].set_ylabel("FPS (log)"); ax[0].set_title("Speed, YOLO11n-seg @ 640")
    for r, b in zip(bars, boards):
        ax[0].text(r.get_x() + r.get_width() / 2, b.fps, f"{b.fps:g}\nlevel {fps_level(b.category, b.fps)}",
                   ha="center", va="bottom", fontsize=8)
    ax[1].bar(names, [joules_per_image(b.watts, b.fps) for b in boards], color="#e9c46a")
    ax[1].set_yscale("log"); ax[1].set_ylabel("J / image (log)"); ax[1].set_title("Energy per image")
    for a in ax:
        a.tick_params(axis="x", labelsize=8)
    fig.suptitle("Board comparison (light blue = estimated, green = measured; sim/boards.yaml)", fontsize=10)
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", default=str(REPO / "deploy/models/rayen_f1/best.pt"))
    ap.add_argument("--images", default=str(REPO / "data/balanced_dataset/dataset_yolo_seg_5D/images/test"))
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--feed-fps", type=float, default=2, help="drone feed rate (new test image per 1/feed s)")
    ap.add_argument("--video-fps", type=int, default=20)
    ap.add_argument("--out", default=str(HERE / "out/board_demo.mp4"))
    ap.add_argument("--live", action="store_true", help="also show the split screen in a window")
    a = ap.parse_args(argv)
    import cv2
    boards = load_boards()
    images = sorted(Path(a.images).glob("*.jpg"))[: math.ceil(a.seconds * a.feed_fps) + 1]
    seg, box = predict_frames(a.weights, images)
    comparison_figure(boards, REPO / "figures/boards_comparison.png")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    first = compose(0, boards, seg, box, a.feed_fps)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.video_fps, (first.shape[1], first.shape[0]))
    for i in range(int(a.seconds * a.video_fps)):
        frame = compose(i / a.video_fps, boards, seg, box, a.feed_fps)
        vw.write(frame)
        if i == int(6 * a.video_fps):
            cv2.imwrite(str(REPO / "figures/boards_demo_frame.png"), frame)
        if a.live:
            cv2.imshow("board simulator", cv2.resize(frame, None, fx=0.6, fy=0.6))
            if cv2.waitKey(int(1000 / a.video_fps)) == 27:
                break
    vw.release()
    print(f"wrote {out}, figures/boards_demo_frame.png, figures/boards_comparison.png")


if __name__ == "__main__":
    main()

"""Cut drone sprites and empty background plates out of the demo clips, for the synthetic benchmark.

    python scripts/make_bench_assets.py      # needs clips/ (python scripts/download_clips.py)

Writes assets/sprites/*.png (drone with transparent background) and assets/plates/*.jpg
(drone-free sky/terrain). Both are committed, so the benchmark runs without the clips.
Sources and licenses: assets/CREDITS.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dronetrack.detector import Detector  # noqa: E402

CLIPS = ROOT / "clips"
OUT = ROOT / "assets"

# (clip, time in s, min detection confidence) for sprites
SPRITES = [
    ("makerfaire", 1.0, 0.5), ("makerfaire", 12.0, 0.5), ("makerfaire", 17.0, 0.5),
    ("magiclab24", 92.0, 0.4), ("magiclab24", 104.0, 0.4),
    ("blm_training", 2.0, 0.5), ("blm_training", 17.6, 0.5), ("blm_training", 25.3, 0.5),
    ("usgs_takeoff", 21.5, 0.5), ("usgs_takeoff", 24.6, 0.5),
]
# (name, clip, time, crop x0, y0, x1, y1 in source pixels, inpaint the detected drone?)
PLATES = [
    ("cloudy", "makerfaire", 8.0, 0, 70, 640, 400, True),
    ("blue", "grafen_targets", 26.7, 0, 30, 854, 480, True),
    ("terrain", "hawk_drone", 3.0, 0, 0, 854, 480, False),
]


def read_frame(clip: str, t: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(CLIPS / f"dronetrack_{clip}.webm"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * cap.get(cv2.CAP_PROP_FPS))))
    ok, f = cap.read()
    if not ok:
        raise RuntimeError(f"{clip} @ {t}s")
    return f


def cut_sprite(frame: np.ndarray, box) -> np.ndarray:
    """BGRA crop where alpha = how different each pixel is from the surrounding sky."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    p = 0.35
    X1, Y1 = int(max(0, x1 - p * w)), int(max(0, y1 - p * h))
    X2, Y2 = int(min(frame.shape[1], x2 + p * w)), int(min(frame.shape[0], y2 + p * h))
    crop = frame[Y1:Y2, X1:X2].astype(np.float32)
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(border, axis=0)
    spread = np.median(np.abs(border - bg)) + 4
    diff = np.abs(crop - bg).max(axis=2)
    alpha = np.clip((diff - 2 * spread) / (6 * spread), 0, 1)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    # trim to the opaque part
    ys, xs = np.where(alpha > 0.2)
    crop, alpha = crop[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], alpha[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return np.dstack([crop, alpha * 255]).astype(np.uint8)


def main() -> None:
    det = Detector(imgsz=1280, conf=0.3)
    (OUT / "sprites").mkdir(parents=True, exist_ok=True)
    (OUT / "plates").mkdir(parents=True, exist_ok=True)
    n = 0
    for clip, t, cmin in SPRITES:
        f = read_frame(clip, t)
        for x1, y1, x2, y2, c in det.detect(f):
            if c < cmin or (x2 - x1) < 14:
                continue
            spr = cut_sprite(f, (x1, y1, x2, y2))
            if spr.shape[0] < 8 or spr.shape[1] < 12:
                continue
            n += 1
            cv2.imwrite(str(OUT / "sprites" / f"{clip}_{t:g}_{n:02d}.png"), spr)
    print(f"{n} sprites")
    for name, clip, t, x0, y0, x1, y1, inpaint in PLATES:
        f = read_frame(clip, t)
        if inpaint:
            mask = np.zeros(f.shape[:2], np.uint8)
            for bx1, by1, bx2, by2, _ in det.detect(f):
                pw, ph = 0.3 * (bx2 - bx1), 0.3 * (by2 - by1)
                cv2.rectangle(mask, (int(bx1 - pw), int(by1 - ph)), (int(bx2 + pw), int(by2 + ph)), 255, -1)
            f = cv2.inpaint(f, mask, 7, cv2.INPAINT_TELEA)
        cv2.imwrite(str(OUT / "plates" / f"{name}.jpg"), f[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("plates:", [p[0] for p in PLATES])


if __name__ == "__main__":
    main()

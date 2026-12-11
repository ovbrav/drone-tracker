"""Synthetic drone videos with exact ground truth, for measuring tracking quality.

Real clips have no per-frame labels, so ID switches can't be counted on them. Here
real drone sprites (cut from the demo clips) are flown over real sky/terrain plates
along random smooth paths, with a slowly panning, jittering camera and video-like
noise. Because we place every drone, we know its true box and ID in every frame.

Scenarios include paths that cross, which is where trackers swap IDs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"


@dataclass
class SeqSpec:
    name: str
    plate: str
    n_drones: int
    seconds: float = 10.0
    fps: float = 30.0
    size: tuple[int, int] = (640, 360)
    min_w: float = 14.0  # drone width range in pixels
    max_w: float = 44.0
    max_speed: float = 140.0  # px/s
    crossing: bool = False  # force two drones to cross paths mid-sequence
    pan: float = 15.0  # camera pan speed px/s
    seed: int = 0


def default_suite(seed_base: int = 100, prefix: str = "seq") -> list[SeqSpec]:
    """12 sky sequences: 1-6 drones, half with forced crossings, camera still / slow pan / faster pan.
    The test suite uses seeds 100-111; tracker settings are tuned on `tuning_suite()` (other seeds)."""
    plates = ["blue", "cloudy"]
    specs = []
    for i in range(12):
        specs.append(SeqSpec(
            name=f"{prefix}{i + 1:02d}_{plates[i % 2]}",
            plate=plates[i % 2],
            n_drones=[1, 2, 3, 4, 5, 6][i % 6],
            crossing=i % 4 in (1, 2),
            pan=[0.0, 15.0, 30.0][i % 3],
            seed=seed_base + i,
        ))
    return specs


def tuning_suite() -> list[SeqSpec]:
    """Same recipe as the test suite with different random seeds, used only for picking settings."""
    return default_suite(seed_base=300, prefix="tune")


def terrain_suite() -> list[SeqSpec]:
    """Drones seen from above against forest and fields: a known weak spot of the detector."""
    return [SeqSpec(name=f"terrain{i + 1:02d}", plate="terrain", n_drones=3, crossing=bool(i), pan=15.0, seed=500 + i)
            for i in range(2)]


def _load_sprites() -> list[tuple[str, np.ndarray]]:
    files = sorted((ASSETS / "sprites").glob("*.png"))
    if not files:
        raise FileNotFoundError("no sprites in assets/sprites (run scripts/make_bench_assets.py)")
    return [(f.stem, cv2.imread(str(f), cv2.IMREAD_UNCHANGED)) for f in files]


def _path(rng: np.random.Generator, n: int, fps: float, W: int, H: int, w: float, max_speed: float,
          start=None, target=None) -> np.ndarray:
    """Smooth random flight path of n points (cx, cy), kept inside the frame.
    If `start`/`target` are given, the drone flies from start through target (for crossings)."""
    m = w  # margin
    if start is not None:
        p = np.array(start, float)
        d = np.array(target, float) - p
        heading = math.atan2(d[1], d[0])
        speed = np.linalg.norm(d) / (n / 2 / fps)
    else:
        p = np.array([rng.uniform(m, W - m), rng.uniform(m, H * 0.85)])
        heading = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(0.15, 1.0) * max_speed
    turn = 0.0
    pts = np.zeros((n, 2))
    for i in range(n):
        if start is None or i > n // 2:
            turn = 0.92 * turn + rng.normal(0, 0.5) / fps * 6  # smoothed random turn rate (rad/s)
            heading += turn / fps
            speed = float(np.clip(speed + rng.normal(0, 25) / fps * 3, 0.1 * max_speed, max_speed))
        v = np.array([math.cos(heading), math.sin(heading)]) * speed / fps
        p = p + v
        for k, lo, hi in ((0, m, W - m), (1, m, H - m)):
            if p[k] < lo or p[k] > hi:  # bounce off the frame edge
                p[k] = np.clip(p[k], lo, hi)
                heading = math.atan2(-math.sin(heading), math.cos(heading)) if k else math.pi - heading
        pts[i] = p
    return pts


def plan(spec: SeqSpec) -> list[dict]:
    """Which sprite and size each drone gets (for reporting); same order as the IDs in `generate`."""
    return [{"id": i + 1, "sprite": name, "width": spr.shape[1]} for i, (name, spr, _) in enumerate(_drones(spec)[1])]


def _drones(spec: SeqSpec):
    rng = np.random.default_rng(spec.seed)
    W, H = spec.size
    n = int(spec.seconds * spec.fps)
    plate = cv2.imread(str(ASSETS / "plates" / f"{spec.plate}.jpg"))
    pan_px = spec.pan * spec.seconds
    scale = max((W + pan_px + 20) / plate.shape[1], (H + 20) / plate.shape[0])
    plate = cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    sprites = _load_sprites()

    drones = []
    for k in range(spec.n_drones):
        name, spr = sprites[rng.integers(len(sprites))]
        w = rng.uniform(spec.min_w, spec.max_w)
        s = w / spr.shape[1]
        spr = cv2.resize(spr, (max(4, round(spr.shape[1] * s)), max(3, round(spr.shape[0] * s))), interpolation=cv2.INTER_AREA)
        if spec.crossing and k < 2:
            a, b = np.array([W * 0.2, H * 0.4]), np.array([W * 0.8, H * 0.55])
            start, target = (a, (a + b) / 2) if k == 0 else ((b[0], a[1]), (a + b) / 2 + [0, 4])
            path = _path(rng, n, spec.fps, W, H, w, spec.max_speed, start, target)
        else:
            path = _path(rng, n, spec.fps, W, H, w, spec.max_speed)
        drones.append((name, spr, path))
    return rng, drones, plate


def generate(spec: SeqSpec):
    """Yields (frame_bgr, gt) per frame; gt is an (N, 5) array [x1, y1, x2, y2, id]."""
    rng, drones, plate = _drones(spec)
    W, H = spec.size
    n = int(spec.seconds * spec.fps)
    pan_dir = rng.choice([-1, 1])
    x_start = 10 if pan_dir > 0 else plate.shape[1] - W - 10
    for i in range(n):
        t = i / spec.fps
        ox = int(round(x_start + pan_dir * spec.pan * t + rng.normal(0, 0.8)))
        oy = int(round(10 + rng.normal(0, 0.8)))
        ox = int(np.clip(ox, 0, plate.shape[1] - W))
        oy = int(np.clip(oy, 0, plate.shape[0] - H))
        frame = plate[oy : oy + H, ox : ox + W].astype(np.float32)
        gt = []
        for did, (_, spr, path) in enumerate(drones, start=1):
            cx, cy = path[i]
            sh, sw = spr.shape[:2]
            x1, y1 = int(round(cx - sw / 2)), int(round(cy - sh / 2))
            fx1, fy1, fx2, fy2 = max(0, x1), max(0, y1), min(W, x1 + sw), min(H, y1 + sh)
            if fx2 <= fx1 or fy2 <= fy1:
                continue
            crop = spr[fy1 - y1 : fy2 - y1, fx1 - x1 : fx2 - x1].astype(np.float32)
            a = crop[:, :, 3:] / 255.0
            frame[fy1:fy2, fx1:fx2] = crop[:, :, :3] * a + frame[fy1:fy2, fx1:fx2] * (1 - a)
            gt.append([fx1, fy1, fx2, fy2, did])
        frame += rng.normal(0, 3.0, frame.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        # round-trip through JPEG to mimic compressed video
        frame = cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
        yield frame, np.array(gt, dtype=np.float32).reshape(-1, 5)

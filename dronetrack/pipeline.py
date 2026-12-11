"""Video in, tracked console video + logs out.

    detector -> tracker -> analytics (speed, heading, zones, alerts) -> console renderer
"""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .analytics import Analytics, AnalyticsConfig, Zone
from .detector import Detector
from .trackers import Tracker


def load_zones(path: str | Path | None) -> list[Zone]:
    if not path:
        return []
    with open(path) as f:
        data = json.load(f)
    return [Zone.from_dict(z) for z in data.get("zones", data if isinstance(data, list) else [])]


@dataclass
class RunStats:
    frames: int = 0
    video_fps: float = 0.0
    width: int = 0
    height: int = 0
    detect_ms: list = field(default_factory=list)
    track_ms: list = field(default_factory=list)
    render_ms: list = field(default_factory=list)
    track_lengths_s: dict = field(default_factory=dict)

    def summary(self) -> dict:
        def med(a):
            return round(float(np.median(a)), 2) if a else None

        pipe = [d + t for d, t in zip(self.detect_ms, self.track_ms, strict=False)]
        return {
            "frames": self.frames,
            "video_fps": round(self.video_fps, 2),
            "resolution": f"{self.width}x{self.height}",
            "median_detect_ms": med(self.detect_ms),
            "median_track_ms": med(self.track_ms),
            "median_render_ms": med(self.render_ms),
            "tracking_fps": round(float(1000 / np.median(pipe)), 1) if pipe else None,
            "end_to_end_fps": round(float(1000 / np.median([p + r for p, r in zip(pipe, self.render_ms, strict=False)])), 1)
            if self.render_ms else None,
        }


def run(video: str | Path, out_video: str | Path | None = None, *, zones: list[Zone] | None = None,
        weights: str | Path | None = None, imgsz: int = 640, tracker: str = "bytetrack-drone",
        start: float = 0.0, end: float | None = None, out_dir: str | Path | None = None,
        analytics_cfg: AnalyticsConfig | None = None, camera: str = "CAM-01", render: bool = True,
        progress: bool = True, device: str | None = None) -> dict:
    """Process one video. Writes (when given) the console video, plus events.jsonl,
    tracks.csv and summary.json into `out_dir`. Returns the summary dict."""
    from .hud import Console

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last_frame = min(n_total, int(round(end * fps))) if end else n_total
    first_frame = int(round(start * fps))

    det = Detector(weights, imgsz=imgsz, device=device) if weights else Detector(imgsz=imgsz, device=device)
    trk = Tracker(tracker, fps=fps)
    an = Analytics(zones, analytics_cfg)
    stats = RunStats(video_fps=fps, width=w, height=h)
    console = writer = None
    if render:
        console = Console(w, h, camera=camera, footer=f"{det.name}  ·  {trk.name}  ·  {imgsz}px")
        if out_video:
            Path(out_video).parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (console.W, console.H))

    out_dir = Path(out_dir) if out_dir else None
    rows = []
    recent = deque(maxlen=30)
    i = first_frame
    while i < last_frame:
        ok, frame = cap.read()
        if not ok:
            break
        t = (i - first_frame) / fps
        dets = det.detect(frame)
        t0 = time.perf_counter()
        tracks = trk.update(dets, frame)
        an.update(t, tracks, w, h)
        track_ms = (time.perf_counter() - t0) * 1000
        stats.detect_ms.append(det.last_ms)
        stats.track_ms.append(track_ms)
        recent.append(det.last_ms + track_ms)
        for x1, y1, x2, y2, tid, conf in tracks:
            s = an.tracks.get(int(tid))
            rows.append([i, round(t, 3), int(tid), an.label(int(tid)), round(float(x1), 1), round(float(y1), 1),
                         round(float(x2), 1), round(float(y2), 1), round(float(conf), 3),
                         round(s.speed_px, 1) if s else "", round(s.speed_ms, 2) if s and s.speed_ms else "",
                         round(s.heading, 1) if s else ""])
        if console is not None:
            t1 = time.perf_counter()
            pipe_fps = 1000 / np.mean(recent)
            img = console.render(frame, an, fps=pipe_fps, det_ms=det.last_ms, frame_idx=i - first_frame)
            stats.render_ms.append((time.perf_counter() - t1) * 1000)
            if writer is not None:
                writer.write(img)
        stats.frames += 1
        if progress and stats.frames % 50 == 0:
            print(f"  frame {stats.frames}/{last_frame - first_frame}  tracks={len(an.active())}  "
                  f"det={det.last_ms:.0f}ms", flush=True)
        i += 1
    cap.release()
    if writer is not None:
        writer.release()

    summary = stats.summary()
    lengths = {}
    for e in an.events:
        if e.kind == "NEW":
            lengths[e.track_id] = [e.t, None]
        elif e.kind == "LOST" and e.track_id in lengths:
            lengths[e.track_id][1] = e.t
    summary.update({
        "video": Path(video).name,
        "start_s": start,
        "tracker": trk.name,
        "detector": det.name,
        "imgsz": imgsz,
        "confirmed_tracks": len(an.announced_ids),
        "events": {k: sum(1 for e in an.events if e.kind == k) for k in ("NEW", "LOST", "ENTER", "EXIT", "LOITER", "APPROACH")},
    })
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "events.jsonl", "w") as f:
            for e in an.events:
                f.write(json.dumps(e.to_dict()) + "\n")
        with open(out_dir / "tracks.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "t", "track_id", "label", "x1", "y1", "x2", "y2", "conf", "speed_px_s", "speed_ms_est", "heading_deg"])
            wr.writerows(rows)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary

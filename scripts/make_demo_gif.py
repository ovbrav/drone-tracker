"""Render the README demo GIFs from the demo clips.

    python scripts/make_demo_gif.py            # needs clips/ and ffmpeg

docs/demo.gif         four drones, one flies into a restricted zone (MagicLab clip, 1280px detector input)
docs/demo-sky.gif     one drone against clouds, handheld camera (Maker Faire clip)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dronetrack.analytics import AnalyticsConfig  # noqa: E402
from dronetrack.pipeline import load_zones, run  # noqa: E402

DEMOS = [
    # out, clip, start, end, imgsz, zones, gif width, fps, speed-up
    ("demo.gif", "magiclab24", 89, 107, 1280, "zones/magiclab.json", 960, 10, 1.5),
    ("demo-sky.gif", "makerfaire", 0, 12, 640, None, 720, 10, 1.5),
]


def to_gif(mp4: Path, gif: Path, width: int, fps: int, speed: float) -> None:
    vf = f"setpts=PTS/{speed},fps={fps},scale={width}:-1:flags=lanczos"
    with tempfile.TemporaryDirectory() as tmp:
        pal = Path(tmp) / "pal.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff", str(pal)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(pal), "-lavfi",
                        f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", str(gif)], check=True)


def main() -> None:
    (ROOT / "docs").mkdir(exist_ok=True)
    for out, clip, start, end, imgsz, zones, width, fps, speed in DEMOS:
        mp4 = ROOT / "runs" / f"{Path(out).stem}.mp4"
        run(ROOT / "clips" / f"dronetrack_{clip}.webm", mp4, zones=load_zones(ROOT / zones if zones else None),
            imgsz=imgsz, start=start, end=end, out_dir=ROOT / "runs" / Path(out).stem, progress=False,
            analytics_cfg=AnalyticsConfig(loiter_s=3))
        to_gif(mp4, ROOT / "docs" / out, width, fps, speed)
        print(f"docs/{out}: {(ROOT / 'docs' / out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

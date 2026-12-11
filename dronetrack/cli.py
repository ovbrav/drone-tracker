"""Command line: `python -m dronetrack run VIDEO` and `python -m dronetrack bench`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analytics import AnalyticsConfig


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="dronetrack", description="Track drones in video with a counter-UAS style console.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="track drones in a video and render the console")
    r.add_argument("video", type=Path)
    r.add_argument("--out", type=Path, help="console video to write (.mp4); default: runs/<video>/console.mp4")
    r.add_argument("--zones", type=Path, help="JSON file of zones (see zones/*.json)")
    r.add_argument("--imgsz", type=int, default=640, help="detector input size; 1280 finds much smaller drones, ~3x slower")
    r.add_argument("--tracker", default="bytetrack-drone", help="config name in configs/ or a path to a .yaml")
    r.add_argument("--weights", type=Path, help="detector weights (.pt, .onnx or .mlpackage)")
    r.add_argument("--device", help="e.g. cpu, mps, 0")
    r.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    r.add_argument("--end", type=float, help="end time in seconds")
    r.add_argument("--loiter", type=float, default=5.0, help="seconds inside a zone before a LOITER alert")
    r.add_argument("--drone-span", type=float, default=0.35, help="assumed drone width in metres, for the m/s estimate")
    r.add_argument("--camera", default="CAM-01", help="camera name shown on the console")
    r.add_argument("--no-render", action="store_true", help="only write logs (faster)")

    b = sub.add_parser("bench", help="score trackers on the synthetic ground-truth suite")
    b.add_argument("--sizes", type=int, nargs="+", default=[640, 1280])
    b.add_argument("--no-sweep", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .pipeline import load_zones, run

        out_dir = Path("runs") / a.video.stem
        out = None if a.no_render else (a.out or out_dir / "console.mp4")
        s = run(a.video, out, zones=load_zones(a.zones), weights=a.weights, imgsz=a.imgsz, tracker=a.tracker,
                start=a.start, end=a.end, out_dir=out_dir, render=not a.no_render, device=a.device, camera=a.camera,
                analytics_cfg=AnalyticsConfig(loiter_s=a.loiter, drone_span_m=a.drone_span))
        print(json.dumps(s, indent=2, default=float))
        print(f"logs: {out_dir}/events.jsonl, tracks.csv, summary.json" + (f"; video: {out}" if out else ""))
    elif a.cmd == "bench":
        from .bench import main as bench

        bench(sizes=tuple(a.sizes), do_sweep=not a.no_sweep)


if __name__ == "__main__":
    main()

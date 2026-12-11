"""Run the tracker on the real demo clips and write results/real_clips.md.

    python scripts/eval_real_clips.py          # needs clips/ (python scripts/download_clips.py)

Real clips have no per-frame labels, so this reports what can be checked by eye:
how many drones are really in the shot vs how many track IDs the tracker handed out,
how much of the shot each drone stayed tracked, false tracks on a no-drone clip, and speed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dronetrack.analytics import AnalyticsConfig  # noqa: E402
from dronetrack.pipeline import load_zones, run  # noqa: E402

# clip, start, end, imgsz, drones actually in the shot (counted by eye), zones, note
CASES = [
    ("makerfaire", 0, None, 640, 1, None, "one drone in a cloudy sky, handheld camera following it"),
    ("magiclab24", 89, 107, 1280, 4, "zones/magiclab.json", "four small drones indoors, one shot, slow pan"),
    ("magiclab24", 89, 107, 640, 4, "zones/magiclab.json", "same shot at the detector's default input size"),
    ("hawk_drone", 0, None, 640, 0, None, "no drone in view (filmed from one); a hawk attacks the camera"),
]


def main() -> None:
    rows = []
    for clip, start, end, imgsz, truth, zones, note in CASES:
        out = ROOT / "results" / "real" / f"{clip}_{imgsz}"
        s = run(ROOT / "clips" / f"dronetrack_{clip}.webm", None, zones=load_zones(ROOT / zones if zones else None),
                imgsz=imgsz, start=start, end=end, out_dir=out, render=False, progress=False,
                analytics_cfg=AnalyticsConfig(loiter_s=3))
        # share of frames in which each confirmed track was present
        import csv

        frames = s["frames"]
        per = {}
        with open(out / "tracks.csv") as f:
            for r in csv.DictReader(f):
                per[r["track_id"]] = per.get(r["track_id"], 0) + 1
        confirmed = sorted(per.values(), reverse=True)[: s["confirmed_tracks"]]
        coverage = (sum(confirmed[:truth]) / (frames * truth)) if truth else None
        rows.append({"clip": clip, "start": start, "end": end, "imgsz": imgsz, "drones_in_shot": truth,
                     "track_ids": s["confirmed_tracks"], "coverage": coverage, "frames": frames,
                     "tracking_fps": s["tracking_fps"], "detect_ms": s["median_detect_ms"], "note": note,
                     "events": s["events"]})
        print(rows[-1], flush=True)
    (ROOT / "results" / "real_clips.json").write_text(json.dumps(rows, indent=1, default=float))
    L = ["# Real clips", "",
         "No per-frame labels exist for these clips, so the checks are: drones actually in the shot (counted by eye)",
         "vs. track IDs handed out (ideal: equal), and the share of frames each real drone was tracked in.",
         "Tracker: ByteTrack (drone-tuned). FPS = detector + tracker per frame on a 4-core cloud CPU (Xeon 2.1 GHz), no GPU.", "",
         "| Clip | Section | Detector input | Drones in shot | Track IDs | Frames tracked | Tracking FPS | Note |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sec = f"{r['start']}-{r['end']} s" if r["end"] else "whole clip"
        cov = f"{r['coverage']:.0%}" if r["coverage"] is not None else "n/a"
        L.append(f"| {r['clip']} | {sec} | {r['imgsz']}px | {r['drones_in_shot']} | {r['track_ids']} | {cov} | "
                 f"{r['tracking_fps']:.0f} | {r['note']} |")
    (ROOT / "results" / "real_clips.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
